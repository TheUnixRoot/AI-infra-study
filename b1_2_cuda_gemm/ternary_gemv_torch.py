"""Baseline naive de GEMV ternario empaquetado 2-bit en PyTorch + CUDA (GTX 1050 sm_61).

Codificacion de 2 bits por peso (LSB primero dentro de int32):
  00 ->  0.0
  01 -> +1.0
  10 -> -1.0
  11 ->  0.0
W_packed: [M, K // 16] int32
scales:   [M, K // 128] float32
x:        [K] float32
Devuelve y: [M] float32
"""

from __future__ import annotations

import torch


def ternary_gemv(W_packed: torch.Tensor, scales: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Calcula y = (decode(W_packed) * scales) @ x en CUDA."""
    M, k_words = W_packed.shape
    K = k_words * 16
    k_groups = K // 128

    # Baseline naive: bucle en Python sobre los 16 offsets de 2 bits + reshape por grupo
    unpacked = torch.empty((M, k_words, 16), dtype=torch.float32, device=W_packed.device)
    for i in range(16):
        code = (W_packed >> (i * 2)) & 0x3
        w = torch.where(code == 1, 1.0, torch.where(code == 2, -1.0, 0.0))
        unpacked[:, :, i] = w

    W_fp = unpacked.reshape(M, k_groups, 128) * scales.unsqueeze(-1)
    return torch.matmul(W_fp.reshape(M, K), x)
