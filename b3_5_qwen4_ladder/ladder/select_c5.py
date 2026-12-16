"""Criterio C5 de selección de expertos (cambio 9 del plan).

Por capa l, con estadísticas de calibración de `stream_stats_v2.py` (una fila por dominio de `router_cal`):
  1. REAP normalizado por capa y dominio: cada vector reap[d, :] se divide por su suma (participación del experto en ese
     dominio), así ningún dominio con mayor ||f||_2 o textos más largos monopoliza la puntuación.
  2. score = media de los 8 dominios + alpha · REAP normalizado del clean_syntax_backbone.
  3. Protección INCONDICIONAL: los top-`protect` expertos del backbone por número de activaciones top-8 entran siempre.
  4. Se completa hasta K (uniforme en todas las capas: `{arch}.expert_count` del GGUF) por score. Sin ratios contrastivos.
"""
from __future__ import annotations

import numpy as np


def normalize_rows(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    s = x.sum(axis=-1, keepdims=True)
    return np.divide(x, s, out=np.zeros_like(x), where=s > 0)


def c5_scores(reap_dom: np.ndarray, reap_bb: np.ndarray, alpha: float) -> np.ndarray:
    """reap_dom: [D, E] REAP total por dominio; reap_bb: [E] REAP del backbone. Devuelve [E]."""
    reap_dom = np.atleast_2d(reap_dom)
    return normalize_rows(reap_dom).mean(axis=0) + alpha * normalize_rows(np.asarray(reap_bb)[None, :])[0]


def select_c5(reap_dom: np.ndarray, reap_bb: np.ndarray, hits_bb: np.ndarray, k: int,
              alpha: float = 0.15, protect: int = 8) -> np.ndarray:
    """Índices (ordenados) de los K expertos que se conservan en una capa."""
    E = np.asarray(hits_bb).shape[0]
    if not (protect <= k <= E):
        raise ValueError(f"se requiere protect <= k <= E ({protect} <= {k} <= {E})")
    prot = np.argsort(-np.asarray(hits_bb, dtype=np.float64), kind="stable")[:protect]
    score = c5_scores(reap_dom, reap_bb, alpha)
    score = score.copy()
    score[prot] = np.inf
    keep = np.argsort(-score, kind="stable")[:k]
    return np.sort(keep)


def select_c5_all_layers(reap_dom: np.ndarray, reap_bb: np.ndarray, hits_bb: np.ndarray, k: int,
                         alpha: float = 0.15, protect: int = 8) -> list[list[int]]:
    """reap_dom: [L, D, E]; reap_bb, hits_bb: [L, E]. K uniforme por capa."""
    return [[int(e) for e in select_c5(reap_dom[l], reap_bb[l], hits_bb[l], k, alpha, protect)]
            for l in range(reap_dom.shape[0])]
