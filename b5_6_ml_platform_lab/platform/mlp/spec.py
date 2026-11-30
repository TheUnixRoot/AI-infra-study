"""JobSpec: el contrato que firma el usuario (API v1). Diseño propio, ilustrativo (ver guía 07, micro-lectura 5).

Reglas de diseño:
- ``extra="forbid"``: un campo desconocido es un error (422), no se ignora en silencio.
- Campos nuevos en /v1 solo si son opcionales; romper el contrato exige /v2.
- La huella (``fingerprint``) es el hash del JSON canónico: la usa la idempotencia para saber si dos envíos son "el mismo".
"""
from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

DNS_LABEL = r"^[a-z0-9]([-a-z0-9]*[a-z0-9])?$"

# Mismas WorkloadPriorityClass que b5_4_k8s_gpu_lab/kueue/20-priority-classes.yaml (valores ilustrativos).
# El usuario elige una de estas; "inference-critical" no está permitida para entrenamiento (no se puede colar).
PRIORITY_VALUES = {"training-standard": 1000, "batch-low": 100}


class JobSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    tenant: str = Field(pattern=DNS_LABEL, max_length=30, description="equipo; namespace y LocalQueue en K8s")
    name: str = Field(pattern=DNS_LABEL, max_length=30, description="nombre legible del job")
    image: str = Field(min_length=1, max_length=255)
    entrypoint: list[str] = Field(min_length=1, description="argv; 'python' se sustituye por el intérprete local")
    framework: Literal["torch", "ray"] = "torch"
    num_workers: int = Field(default=1, ge=1, le=64)
    gpus_per_worker: int = Field(default=0, ge=0, le=8)
    cpu: float = Field(default=1.0, gt=0, le=64, description="CPU por worker")
    memory: str = Field(default="2Gi", pattern=r"^[1-9][0-9]*(Mi|Gi)$", description="memoria por worker")
    priority_class: Literal["training-standard", "batch-low"] = "training-standard"
    max_retries: int = Field(default=2, ge=0, le=10, description="reintentos por fallo de infraestructura")
    checkpoint_dir: str | None = Field(default=None, max_length=1024)
    env: dict[str, str] = Field(default_factory=dict)

    def resources(self) -> dict[str, float]:
        """Petición total del job (todos los workers): lo que la cuota tiene que reservar de golpe (gang)."""
        return {"cpu": self.num_workers * self.cpu, "gpu": float(self.num_workers * self.gpus_per_worker)}

    def fingerprint(self) -> str:
        canon = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canon.encode()).hexdigest()

    @property
    def priority_value(self) -> int:
        return PRIORITY_VALUES[self.priority_class]
