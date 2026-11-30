"""Cuota por tenant con préstamo dentro de una cohorte (estilo Kueue, muy simplificado; el gym p38 es la versión completa).

Por recurso r (``cpu``, ``gpu``) y tenant t:
- ``nominal[t][r]``: lo garantizado. La suma de nominales de todos los tenants es la capacidad de la cohorte.
- ``borrowing_limit[t][r]``: cuánto puede tomar prestado por encima de su nominal (de lo que otros no usan).

Un job se admite si, para cada recurso:  uso[t] + pide <= nominal[t] + borrowing_limit[t]  y  uso_cohorte + pide <= capacidad.
Sin expropiación (``reclaim``) ni flavors: eso lo hace Kueue en el clúster (b5_4 y k8s/ de este lab).
La admisión es todo o nada (gang): se reserva la petición de todos los workers de golpe.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field

RESOURCES = ("cpu", "gpu")


@dataclass(frozen=True)
class TenantQuota:
    nominal: dict[str, float]
    borrowing_limit: dict[str, float] = field(default_factory=dict)

    def ceiling(self, r: str) -> float:
        return self.nominal.get(r, 0.0) + self.borrowing_limit.get(r, 0.0)


class UnknownTenant(KeyError):
    """El tenant no tiene cuota en la plataforma."""


class QuotaManager:
    def __init__(self, tenants: dict[str, TenantQuota]) -> None:
        self._tenants = dict(tenants)
        self._usage = {t: {r: 0.0 for r in RESOURCES} for t in tenants}
        self._lock = threading.Lock()

    @classmethod
    def from_config(cls, cfg: dict) -> "QuotaManager":
        return cls({name: TenantQuota(nominal={k: float(v) for k, v in t.get("nominal", {}).items()},
                                      borrowing_limit={k: float(v) for k, v in t.get("borrowing_limit", {}).items()})
                    for name, t in cfg["tenants"].items()})

    def _quota(self, tenant: str) -> TenantQuota:
        if tenant not in self._tenants:
            raise UnknownTenant(tenant)
        return self._tenants[tenant]

    def capacity(self, r: str) -> float:
        return sum(q.nominal.get(r, 0.0) for q in self._tenants.values())

    def never_fits(self, tenant: str, req: dict[str, float]) -> str | None:
        """Motivo si la petición no cabría NUNCA (ni con la cohorte vacía): la API la rechaza al enviarla (422)."""
        q = self._quota(tenant)
        for r, amount in req.items():
            limit = min(q.ceiling(r), self.capacity(r))
            if amount > limit:
                return f"{r}: pide {amount:g} y el máximo de {tenant} es {limit:g} (nominal + préstamo, acotado por la cohorte)"
        return None

    def try_admit(self, tenant: str, req: dict[str, float]) -> bool:
        q = self._quota(tenant)
        with self._lock:
            used = self._usage[tenant]
            for r, amount in req.items():
                cohort_used = sum(u[r] for u in self._usage.values())
                if used[r] + amount > q.ceiling(r) or cohort_used + amount > self.capacity(r):
                    return False
            for r, amount in req.items():
                used[r] += amount
            return True

    def release(self, tenant: str, req: dict[str, float]) -> None:
        with self._lock:
            used = self._usage[tenant]
            for r, amount in req.items():
                used[r] = max(0.0, used[r] - amount)

    def usage(self) -> dict[str, dict[str, float]]:
        with self._lock:
            return {t: dict(u) for t, u in self._usage.items()}
