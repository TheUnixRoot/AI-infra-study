"""Receta de cuantización mixta para Qwen3.5-4B en GTX 1050 (2 GB VRAM, sm_61).

ÚNICO ARCHIVO MUTABLE (`--target-file`) del experimento `research_chatroom`.
Solo debe definir la receta declarativa de cuantización (`base_type`,
`token_embd_type`, `output_type`, `tensor_rules`, `use_imatrix`) y validadores locales.
"""

from __future__ import annotations

import re
from typing import Any

# Subconjunto estricto verificado en `bin-prism/llama-quantize --help`
ALLOWED_BASE_TYPES: tuple[str, ...] = (
    "IQ2_XXS",
    "IQ2_XS",
    "IQ2_S",
    "IQ2_M",
    "Q2_K",
    "Q2_K_S",
    "IQ3_XXS",
    "IQ3_XS",
)

SUPPORTED_QUANT_TYPES: frozenset[str] = frozenset(
    {
        "IQ2_XXS",
        "IQ2_XS",
        "IQ2_S",
        "IQ2_M",
        "Q2_K",
        "Q2_K_S",
        "IQ3_XXS",
        "IQ3_XS",
        "IQ3_S",
        "IQ3_M",
        "Q3_K",
        "Q3_K_S",
        "Q3_K_M",
        "Q3_K_L",
        "IQ4_NL",
        "IQ4_XS",
        "Q4_K",
        "Q4_K_S",
        "Q4_K_M",
        "Q5_K",
        "Q5_K_S",
        "Q5_K_M",
        "Q6_K",
        "Q8_0",
    }
)


def get_quant_recipe() -> dict[str, Any]:
    """Devuelve la receta de precisión mixta para Qwen3.5-4B -> llama-quantize.

    Baseline inicial: IQ2_XXS uniforme con embedding Q3_K (atado a output) e imatrix
    (~1300 MiB en disco, dejando ~100 MiB de margen VRAM bajo 1900 MiB para promociones selectivas).
    """
    return {
        "base_type": "IQ2_XXS",
        "token_embd_type": "Q3_K",
        "output_type": "Q3_K",
        "tensor_rules": [],
        "use_imatrix": True,
    }


def validate_recipe(recipe: dict[str, Any], *, tied_embeddings: bool = True) -> dict[str, Any]:
    """Valida tipos GGML, regex de tensores y coherencia de embeddings atados."""
    if not isinstance(recipe, dict):
        raise ValueError("La receta debe ser un dict")

    required = {"base_type", "token_embd_type", "output_type", "tensor_rules", "use_imatrix"}
    missing = required - set(recipe.keys())
    if missing:
        raise ValueError(f"Faltan claves obligatorias en la receta: {sorted(missing)}")

    base_type = str(recipe["base_type"])
    if base_type not in ALLOWED_BASE_TYPES:
        raise ValueError(f"base_type {base_type!r} no permitido. Permitidos: {ALLOWED_BASE_TYPES}")

    token_embd_type = str(recipe["token_embd_type"])
    output_type = str(recipe["output_type"])
    for label, qtype in (("token_embd_type", token_embd_type), ("output_type", output_type)):
        if qtype not in SUPPORTED_QUANT_TYPES:
            raise ValueError(f"{label} {qtype!r} no está soportado por nuestro build de llama-quantize")

    if tied_embeddings and output_type != token_embd_type:
        raise ValueError(
            f"token_embd está atado a output.weight: output_type ({output_type}) "
            f"debe coincidir con token_embd_type ({token_embd_type})"
        )

    use_imatrix = recipe["use_imatrix"]
    if not isinstance(use_imatrix, bool):
        raise ValueError("use_imatrix debe ser bool")

    raw_rules = recipe["tensor_rules"]
    if not isinstance(raw_rules, (list, tuple)):
        raise ValueError("tensor_rules debe ser una lista ordenada de tuplas (regex, ggml_type)")

    clean_rules: list[tuple[str, str]] = []
    for idx, item in enumerate(raw_rules):
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"tensor_rules[{idx}] debe ser (regex_tensor, ggml_type)")
        pattern, qtype = item
        if not isinstance(pattern, str) or not pattern.strip():
            raise ValueError(f"tensor_rules[{idx}] tiene regex vacío")
        try:
            re.compile(pattern)
        except re.error as exc:
            raise ValueError(f"tensor_rules[{idx}] regex inválido {pattern!r}: {exc}") from exc
        qtype_str = str(qtype)
        if qtype_str not in SUPPORTED_QUANT_TYPES:
            raise ValueError(f"tensor_rules[{idx}] tipo {qtype_str!r} no soportado")
        clean_rules.append((pattern, qtype_str))

    return {
        "base_type": base_type,
        "token_embd_type": token_embd_type,
        "output_type": output_type,
        "tensor_rules": clean_rules,
        "use_imatrix": use_imatrix,
    }


def build_llama_quantize_args(
    recipe: dict[str, Any],
    input_gguf: str,
    output_gguf: str,
    imatrix_path: str | None = None,
    *,
    nthreads: int = 4,
    tied_embeddings: bool = True,
) -> list[str]:
    """Construye la lista exacta de argumentos para `llama-quantize`."""
    clean = validate_recipe(recipe, tied_embeddings=tied_embeddings)
    args: list[str] = []
    if clean["use_imatrix"]:
        if not imatrix_path:
            raise ValueError("use_imatrix=True requiere ruta válida de imatrix")
        args.extend(["--imatrix", imatrix_path])
    args.extend(["--token-embedding-type", clean["token_embd_type"]])
    if not tied_embeddings:
        args.extend(["--output-tensor-type", clean["output_type"]])
    for regex, qtype in clean["tensor_rules"]:
        args.extend(["--tensor-type", f"{regex}={qtype}"])
    args.extend([input_gguf, output_gguf, clean["base_type"], str(int(nthreads))])
    return args
