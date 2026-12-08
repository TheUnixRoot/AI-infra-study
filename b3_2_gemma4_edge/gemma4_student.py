#!/usr/bin/env python3
"""Estudiante ternario DIFERENCIABLE de Gemma 4 para KL-QAT (Fase B). 0 EUR, sin GPU de pago.

Idea (ver KLQAT_DESIGN.md): el estudiante ES el forward ya validado (`Gemma4Ref`, coseno 0,9999 con llama.cpp), cambiando solo de donde sale cada peso:
  * lineales entrenables del decoder (attn q/k/v/output, ffn gate/up/down; 205 en E2B): latente en la base ROTADA (Hadamard de bloque 512 con signos
    explicitos) + escalas por grupo de 128; `w(name)` devuelve  unfold( STE_PQ2_0(latente, escala) )  en la base original. La rotacion es ortogonal
    (H simetrica, H @ H = I), asi que usar el peso des-rotado es identico a rotar las activaciones como hace llama.cpp en tiempo de ejecucion, y
    `Gemma4Ref.layer` no cambia (ni el KV compartido, ni PLE, ni SWA, ni softcap).
  * el resto (token_embd, PLE, normas, rope_freqs...) se queda como en el GGUF (los protegidos pueden pasar por un round-trip Q6_K con `protected`).
`Gemma4Ref.forward` lleva @torch.no_grad(): aqui se usa `hidden_states` (sin no_grad) y la KL por trozos con softcap.
Reutiliza del motor Qwen validado: TernarySTE, ternary_levels, FoldSpec, fold_weight_np (mismos niveles PQ2_0 que el exportador).
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "b3_1_hadamard_bonsai" / "artifacts" / "qat_handoff_2b_4b"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402

from klqat_paths import ensure_paths  # noqa: E402

ensure_paths()
from klqat_model import FoldSpec, TernarySTE, fold_weight_np, ternary_levels  # noqa: E402

from gemma4_ref import Gemma4Ref  # noqa: E402
from gguf_io import is_gemma4_decoder_linear, kv_as_dict, read_gguf_header  # noqa: E402

GROUP = 128
BLOCK = 512
FP16_MIN_NORMAL = 2.0 ** -14


def read_signs(path: Path) -> dict[int, np.ndarray]:
    """Signos Hadamard por ancho de entrada de un GGUF rotado (`prism.hadamard.sign_widths` / `sign_values`, producidos por apply_hadamard_gemma4.py)."""
    kv = kv_as_dict(read_gguf_header(Path(path)))
    (_, w_raw), (_, v_raw) = kv["prism.hadamard.sign_widths"], kv["prism.hadamard.sign_values"]
    widths = np.frombuffer(w_raw, dtype=np.int32)
    vals = np.frombuffer(v_raw, dtype=np.int32)
    out, o = {}, 0
    for w in widths.tolist():
        out[int(w)] = vals[o:o + w].astype(np.float32)
        o += w
    assert o == vals.size, "sign_values no cuadra con sign_widths"
    return out


def read_block(path: Path) -> int:
    """Tamano de bloque Hadamard de un GGUF rotado (`prism.hadamard.block_size`); falla si falta (nunca se asume)."""
    kv = kv_as_dict(read_gguf_header(Path(path)))
    if "prism.hadamard.block_size" not in kv:
        raise KeyError(f"{path}: sin prism.hadamard.block_size")
    return int(kv["prism.hadamard.block_size"])


def signs_sha256(signs: dict[int, np.ndarray], block: int) -> str:
    """Huella de la BASE rotada: bloque + signos por ancho (ordenados). El pack la lleva y el exportador comprueba que reproduce EXACTAMENTE esa base."""
    import hashlib
    h = hashlib.sha256(b"block=" + str(int(block)).encode())
    for w in sorted(signs):
        h.update(str(int(w)).encode() + np.asarray(signs[w], dtype=np.int8).tobytes())
    return h.hexdigest()


def hidden_states_fn(m: Gemma4Ref, tokens: torch.Tensor, kv_store: dict | None = None, ckpt: bool = False) -> torch.Tensor:
    """Forward hasta `output_norm` para un `Gemma4Ref` o un `Gemma4Student` (sirve tambien de profesor: se llama bajo `torch.no_grad()`).

    ckpt=True: cada capa va en `torch.utils.checkpoint` (no reentrante). El KV compartido NO puede ser un efecto lateral dentro del checkpoint (la
    recomputacion escribiria otro tensor en el dict): las capas DONANTES devuelven (x, k, v) como salidas del checkpoint y las capas que leen KV lo
    reciben como ENTRADAS, de modo que el gradiente de las 20 capas con KV compartido llega a los donantes por el grafo normal."""
    tokens = tokens.to(m.device)
    x, ple = m.embed(tokens)
    pos = torch.arange(tokens.shape[1], device=m.device)
    kv = {} if kv_store is None else kv_store
    use_ckpt = ckpt and torch.is_grad_enabled()
    donors = {m.kv_source(i) for i in range(m.n_layer) if not m.has_kv(i)}
    for il in range(m.n_layer):
        ple_il = None if ple is None else ple[:, :, il]
        if not use_ckpt:
            x = m.layer(il, x, ple_il, pos, kv)
            continue
        if m.has_kv(il):
            def fn(x_, ple_, il=il):
                store: dict = {}
                out = m.layer(il, x_, ple_, pos, store)
                return (out,) + tuple(store[il])
            x, k, v = checkpoint(fn, x, ple_il, use_reentrant=False)
            if il in donors:
                kv[il] = (k, v)
        else:
            src = m.kv_source(il)

            def fn(x_, ple_, k_, v_, il=il, src=src):
                return m.layer(il, x_, ple_, pos, {src: (k_, v_)})
            x = checkpoint(fn, x, ple_il, kv[src][0], kv[src][1], use_reentrant=False)
    return m.rms(x, m.w("output_norm.weight"))


class Gemma4Student(Gemma4Ref):
    """Gemma4Ref con pesos entrenables en la base rotada. `quant=False` usa el latente tal cual (solo para la prueba de paridad)."""

    def __init__(self, path: Path, rot_tensors: dict[str, np.ndarray], signs: dict[int, np.ndarray], device: str = "cpu", group: int = GROUP,
                 grid: str = "fp16", block: int = BLOCK, quant: bool = True, latent_dtype: torch.dtype = torch.float32,
                 protected: dict[str, torch.Tensor] | None = None):
        if latent_dtype not in (torch.float32, torch.float16):
            raise NotImplementedError("latentes y escalas en fp32 (entrenamiento) o fp16 (SOLO validacion/inferencia): con bf16 las escalas se redondean fuera de la rejilla fp16 del warm start (el estado de Adam puede ir en otro tipo)")
        self.lean = latent_dtype == torch.float16       # fp16 es EXACTO para un warm start ya ternario ({-d,0,+d} con d en la rejilla fp16) y ocupa la mitad de RAM; NO sirve para entrenar
        self.latents: dict[str, nn.Parameter] = {}          # antes de super().__init__: Gemma4Ref.__init__ ya llama a self.w()
        self.scales: dict[str, nn.Parameter] = {}
        super().__init__(path, device)
        self.group, self.grid, self.block, self.quant = group, grid, block, quant
        self.fold = FoldSpec(signs, block)
        self.signs_sha = signs_sha256(signs, block)
        names = sorted(n for n in self.tinfo if is_gemma4_decoder_linear(n))
        missing = [n for n in names if n not in rot_tensors]
        if missing:
            raise KeyError(f"faltan {len(missing)} tensores rotados, p. ej. {missing[:3]}")
        for n in names:
            w = torch.as_tensor(np.asarray(rot_tensors[n]), dtype=torch.float32, device=self.device)
            if w.shape[-1] % group or w.shape[-1] % block:
                raise ValueError(f"{n}: ancho de entrada {w.shape[-1]} no es multiplo de {group}/{block}")
            d = w.abs().view(w.shape[0], -1, group).amax(-1)            # amax por grupo: exacto si el latente ya es ternario (warm start)
            self.latents[n] = nn.Parameter(w.to(latent_dtype))
            self.scales[n] = nn.Parameter(d.to(latent_dtype))
        for n, t in (protected or {}).items():                           # protegidos ya redondeados (p. ej. Q6_K) -> se usan en lugar del F16
            self.override[n] = t.to(self.device)

    @classmethod
    def from_original(cls, path: Path, signs: dict[int, np.ndarray], **kw) -> "Gemma4Student":
        """Inicializa los latentes plegando los pesos del GGUF ORIGINAL (sin GPTQ): paridad en F16 exacta con quant=False."""
        ref = Gemma4Ref(path, "cpu")
        rot = {n: fold_weight_np(ref.w(n).numpy(), signs[int(ref.tinfo[n]["dims"][0])], kw.get("block", BLOCK)) for n in ref.tinfo if is_gemma4_decoder_linear(n)}
        del ref
        return cls(path, rot, signs, **kw)

    # ---- parametros ----------------------------------------------------------------------------
    def parameters(self) -> list[nn.Parameter]:
        return list(self.latents.values()) + list(self.scales.values())

    def effective_rot(self, name: str) -> torch.Tensor:
        w = self.latents[name]
        if not self.quant:
            return w.float()
        return TernarySTE.apply(w.float(), self.scales[name].float(), self.group, self.grid)

    def levels(self, name: str) -> tuple[torch.Tensor, torch.Tensor]:
        return ternary_levels(self.latents[name].detach().float(), self.scales[name].detach().float(), self.group, self.grid)

    # ---- forward ---------------------------------------------------------------------------------
    def w(self, name: str, rows: torch.Tensor | None = None) -> torch.Tensor:
        if name in self.latents:
            full = self.fold.unfold_rows(self.effective_rot(name))     # base original: identico a rotar las activaciones (H ortogonal)
            return full if rows is None else full[rows]
        return super().w(name, rows)

    def hidden_states(self, tokens: torch.Tensor, kv_store: dict | None = None, ckpt: bool = False) -> torch.Tensor:
        """tokens [B,T] -> estado final tras `output_norm` [B,T,n_embd]. Con gradiente (a diferencia de Gemma4Ref.forward).
        `ckpt=True`: checkpoint por capa (ver `hidden_states_fn`); mismo resultado y mismos gradientes, menos memoria."""
        return hidden_states_fn(self, tokens, kv_store, ckpt)

    def head_weight(self) -> torch.Tensor:
        return self.w("token_embd.weight" if self.tied_output else "output.weight")

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        lg = h @ self.head_weight().T
        return torch.tanh(lg / self.softcap) * self.softcap if self.softcap else lg


# ---- perdida: KL inversa por trozos con softcap (patron de klqat_model.chunked_kl_ce) ------------------------
def _softcap(lg: torch.Tensor, cap: float) -> torch.Tensor:
    return torch.tanh(lg / cap) * cap if cap else lg


def _chunk_terms(hs, Ws, ht, Wt, y, temperature: float, cap: float):
    ls = _softcap(F.linear(hs, Ws).float(), cap)
    with torch.no_grad():
        lpt = F.log_softmax(_softcap(F.linear(ht, Wt).float(), cap) / temperature, dim=-1)
    lps = F.log_softmax(ls / temperature, dim=-1)
    valid = (y != -100).to(ls.dtype)
    kl = ((lps.exp() * (lps - lpt)).sum(-1) * valid).sum()
    ce = F.cross_entropy(ls, y, reduction="sum", ignore_index=-100)
    return kl, ce


def chunked_kl_ce(hs, Ws, ht, Wt, labels, temperature: float = 2.0, chunk: int = 512, softcap: float = 0.0, grad_ckpt: bool = True):
    """hs/ht [N,H], Ws/Wt [V,H], labels [N] (-100 = ignorar). Los logits [N,V] (V=262144) nunca se materializan enteros."""
    n_valid = (labels != -100).sum().clamp_min(1)
    kl = hs.new_zeros((), dtype=torch.float32)
    ce = hs.new_zeros((), dtype=torch.float32)
    for s in range(0, hs.shape[0], chunk):
        e = s + chunk
        if grad_ckpt and torch.is_grad_enabled() and hs.requires_grad:
            k, c = checkpoint(_chunk_terms, hs[s:e], Ws, ht[s:e], Wt, labels[s:e], temperature, softcap, use_reentrant=False, preserve_rng_state=False)
        else:
            k, c = _chunk_terms(hs[s:e], Ws, ht[s:e], Wt, labels[s:e], temperature, softcap)
        kl, ce = kl + k, ce + c
    return kl / n_valid, ce / n_valid


def kl_ce_loss(hs, Ws, ht, Wt, labels, temperature: float = 2.0, kl_weight: float = 0.85, chunk: int = 512, softcap: float = 0.0):
    """loss = 0.85 * T^2 * KL(student||teacher) + 0.15 * CE: la misma que el KL-QAT de Qwen (sin reinventar hiperparametros)."""
    kl, ce = chunked_kl_ce(hs, Ws, ht, Wt, labels, temperature, chunk, softcap)
    return kl_weight * temperature ** 2 * kl + (1.0 - kl_weight) * ce, kl, ce
