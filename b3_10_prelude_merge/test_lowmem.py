"""Pruebas del AdamW de poca memoria: redondeo insesgado, avance con pasos bajo el ulp, parecido a AdamW fp32 y reanudación exacta."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lowmem_adamw as L  # noqa: E402


class Rounding(unittest.TestCase):
    def test_unbiased_both_signs(self):
        for value in (1.0 + 1.0 / 1024, -(1.0 + 3.0 / 1024), 0.0137, -250.3):
            x = torch.full((400_000,), value)
            got = L.stochastic_bf16(x, torch.Generator().manual_seed(1)).double().mean().item()
            ulp = 2.0 ** (torch.tensor(abs(value)).log2().floor().item() - 7)
            self.assertLess(abs(got - x[0].item()), 0.01 * ulp, (value, got))

    def test_exact_values_stay(self):
        x = torch.tensor([0.0, 1.0, -2.5, 1024.0])
        self.assertTrue(torch.equal(L.stochastic_bf16(x).float(), x))


class Optimiser(unittest.TestCase):
    def test_sub_ulp_steps_accumulate(self):
        p = torch.nn.Parameter(torch.ones(20_000, dtype=torch.bfloat16))
        opt = L.LowMemAdamW([p], lr=1e-4)                  # ulp de 1.0 en bf16 = 7.8e-3
        for _ in range(100):
            p.grad = torch.ones_like(p)
            opt.step()
        self.assertAlmostEqual(p.float().mean().item(), 1.0 - 100 * 1e-4, delta=2e-3)

    def test_close_to_fp32_adamw(self):
        torch.manual_seed(0)
        x = torch.randn(2048, 64)
        y = x @ torch.randn(64, 8)

        def train(low: bool):
            torch.manual_seed(1)
            w = torch.nn.Parameter((torch.randn(64, 8) * 0.1).to(torch.bfloat16 if low else torch.float32))
            opt = L.LowMemAdamW([w], lr=1e-2) if low else torch.optim.AdamW([w], lr=1e-2, betas=(0.9, 0.95), weight_decay=0.0)
            for _ in range(600):
                opt.zero_grad()
                ((x @ w.float() - y) ** 2).mean().backward()
                opt.step()
            with torch.no_grad():
                return ((x @ w.float() - y) ** 2).mean().item(), y.pow(2).mean().item()

        low, scale = train(True)
        ref, _ = train(False)
        self.assertLess(low, 1e-3 * scale)
        self.assertLess(ref, 1e-3 * scale)

    def test_resume_is_exact(self):
        def run(split: bool):
            p = torch.nn.Parameter(torch.linspace(-1, 1, 512).to(torch.bfloat16))
            opt = L.LowMemAdamW([p], lr=1e-3)
            for i in range(20):
                if split and i == 10:
                    sd, saved = opt.state_dict(), p.detach().clone()
                    p = torch.nn.Parameter(saved)
                    opt = L.LowMemAdamW([p], lr=1e-3, seed=999)
                    opt.load_state_dict(sd)
                p.grad = (p.detach().float() * (i + 1)).to(torch.bfloat16)
                opt.step()
            return p.detach()

        self.assertTrue(torch.equal(run(False), run(True)))


if __name__ == "__main__":
    unittest.main()
