"""Inventario simulado de la flota GPU del laboratorio B5.4 (solo stdlib).

Debe coincidir con los nodos KWOK de ``kwok/nodes-gpu.yaml`` (el smoke test lo comprueba).

- 4 nodos ``8x H100`` repartidos en dos dominios de laboratorio ``rail-0`` / ``rail-1``.
- 4 nodos ``4x L40S``.

Los nombres de modelo son los que NVML reporta como nombre de producto (``nvidia-smi --query-gpu=name``) y que
dcgm-exporter publica en la etiqueta ``modelName``; GPU Feature Discovery publica el mismo nombre con los espacios
cambiados por guiones en ``nvidia.com/gpu.product``. Compruébalos siempre en tu nodo real: varían según la variante
(SXM/PCIe, memoria).
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass

# Espacio de nombres fijo para que los UUID sean deterministas entre ejecuciones.
_UUID_NS = uuid.UUID("5b4c7a10-0000-4000-8000-00000000b540")


@dataclass(frozen=True)
class GpuModel:
    model_name: str        # etiqueta modelName de dcgm-exporter
    gfd_product: str       # valor de nvidia.com/gpu.product (GFD)
    gpus_per_node: int
    max_sm_clock_mhz: int  # ilustrativo: solo para generar valores sintéticos plausibles
    power_range_w: tuple   # ilustrativo
    util_range_pct: tuple  # ilustrativo


H100 = GpuModel(
    model_name="NVIDIA H100 80GB HBM3",
    gfd_product="NVIDIA-H100-80GB-HBM3",
    gpus_per_node=8,
    max_sm_clock_mhz=1980,
    power_range_w=(480.0, 690.0),
    util_range_pct=(85.0, 99.0),
)
L40S = GpuModel(
    model_name="NVIDIA L40S",
    gfd_product="NVIDIA-L40S",
    gpus_per_node=4,
    max_sm_clock_mhz=2520,
    power_range_w=(220.0, 340.0),
    util_range_pct=(35.0, 80.0),
)


@dataclass(frozen=True)
class NodeSpec:
    name: str
    model: GpuModel
    nvlink_domain: str | None  # etiqueta de laboratorio topology.nebius.ai/nvlink-domain (ilustrativa)


NODES: tuple[NodeSpec, ...] = (
    NodeSpec("kwok-h100-01", H100, "rail-0"),
    NodeSpec("kwok-h100-02", H100, "rail-0"),
    NodeSpec("kwok-h100-03", H100, "rail-1"),
    NodeSpec("kwok-h100-04", H100, "rail-1"),
    NodeSpec("kwok-l40s-01", L40S, None),
    NodeSpec("kwok-l40s-02", L40S, None),
    NodeSpec("kwok-l40s-03", L40S, None),
    NodeSpec("kwok-l40s-04", L40S, None),
)

NODE_BY_NAME = {n.name: n for n in NODES}


@dataclass(frozen=True)
class GpuSpec:
    node: str
    index: int
    uuid: str
    pci_bus_id: str
    device: str
    model: GpuModel


def gpus_of(node: NodeSpec) -> list[GpuSpec]:
    out = []
    for i in range(node.model.gpus_per_node):
        u = uuid.uuid5(_UUID_NS, f"{node.name}/{i}")
        # Formato de bus PCI como el de dcgm-exporter (dominio de 8 dígitos); los números de bus son inventados.
        bus = 0x18 + i * 0x10
        out.append(GpuSpec(node.name, i, f"GPU-{u}", f"00000000:{bus:02X}:00.0", f"nvidia{i}", node.model))
    return out


def all_gpus() -> list[GpuSpec]:
    return [g for n in NODES for g in gpus_of(n)]


def total_gpus_by_model() -> dict[str, int]:
    out: dict[str, int] = {}
    for n in NODES:
        out[n.model.model_name] = out.get(n.model.model_name, 0) + n.model.gpus_per_node
    return out
