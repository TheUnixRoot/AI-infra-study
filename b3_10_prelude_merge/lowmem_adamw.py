#!/usr/bin/env python3
"""AdamW sin copia maestra fp32 para curar un alumno de ~4 B junto al profesor de 9 B en una H100 de 80 GB.

Los parámetros siguen en BF16, m y v se guardan en BF16 y el cálculo de cada tensor se hace en fp32. La escritura en BF16 usa
redondeo ESTOCÁSTICO: con redondeo al más cercano, un paso menor que medio ulp se perdería siempre; así se conserva en media.
Memoria de optimizador: 4 bytes por parámetro (frente a 12 del esquema master fp32 + Adam fp32 de heal_lib).
"""
from __future__ import annotations

import math

import torch


def stochastic_bf16(x: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """fp32 -> bf16 insesgado: sube o baja al vecino con probabilidad proporcional a la cercanía."""
    bits = x.view(torch.int32)
    noise = torch.randint(0, 1 << 16, bits.shape, device=x.device, generator=generator, dtype=torch.int32)
    # bf16 = los 16 bits altos del fp32: sumar ruido uniforme en los 16 bajos y truncar redondea la magnitud hacia arriba con la
    # probabilidad exacta (signo y magnitud: el acarreo actúa sobre la magnitud, así que es insesgado también en negativos).
    return ((bits + noise) & ~0xFFFF).view(torch.float32).to(torch.bfloat16)


class LowMemAdamW:
    def __init__(self, params, lr: float | list, betas=(0.9, 0.95), eps: float = 1e-8, weight_decay: float = 0.0, seed: int = 1234):
        self.params = list(params)
        self.lrs = lr if isinstance(lr, list) else [lr] * len(self.params)
        assert len(self.lrs) == len(self.params)
        self.betas, self.eps, self.wd, self.steps, self.seed = betas, eps, weight_decay, 0, seed
        self.m = [torch.zeros_like(p, dtype=torch.bfloat16) for p in self.params]
        self.v = [torch.zeros_like(p, dtype=torch.bfloat16) for p in self.params]
        self._gen: dict = {}

    def _generator(self, device) -> torch.Generator:
        if device not in self._gen:
            self._gen[device] = torch.Generator(device=device).manual_seed(self.seed)
        return self._gen[device]

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self, lr_factor: float = 1.0):
        self.steps += 1
        b1, b2 = self.betas
        c1, c2 = 1 - b1 ** self.steps, 1 - b2 ** self.steps
        for p, lr, m, v in zip(self.params, self.lrs, self.m, self.v):
            if p.grad is None:
                continue
            g = p.grad.float()
            gen = self._generator(p.device)
            mf = m.float().mul_(b1).add_(g, alpha=1 - b1)
            # v se guarda como raíz: g^2 no cabe en el rango útil de bf16 con la precisión necesaria
            vf = v.float().square_().mul_(b2).addcmul_(g, g, value=1 - b2)
            upd = (mf / c1) / (vf.div(c2).sqrt_().add_(self.eps))
            x = p.float()
            if self.wd:
                x.mul_(1 - lr * lr_factor * self.wd)
            x.sub_(upd, alpha=lr * lr_factor)
            p.copy_(stochastic_bf16(x, gen))
            m.copy_(stochastic_bf16(mf, gen))
            v.copy_(stochastic_bf16(vf.sqrt_(), gen))
            p.grad = None

    def state_dict(self) -> dict:
        return {"steps": self.steps, "m": [t.cpu() for t in self.m], "v": [t.cpu() for t in self.v],
                "gen": {str(d): g.get_state() for d, g in self._gen.items()}}

    def load_state_dict(self, sd: dict):
        self.steps = sd["steps"]
        for dst, src in zip(self.m, sd["m"]):
            dst.copy_(src)
        for dst, src in zip(self.v, sd["v"]):
            dst.copy_(src)
        for dev, st in sd.get("gen", {}).items():
            self._generator(torch.device(dev)).set_state(st)


def lr_factor(step: int, total: int, warmup: int, floor: float) -> float:
    if step < warmup:
        return (step + 1) / warmup
    t = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * t))
