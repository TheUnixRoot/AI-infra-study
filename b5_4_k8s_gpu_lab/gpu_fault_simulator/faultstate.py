"""Estado de fallos compartido entre ``exporter.py`` e ``inject_fault.py`` (solo stdlib).

El estado vive en un fichero JSON (escritura atómica con ``os.replace``) para que el exporter y el inyector puedan
ser procesos distintos. En el clúster se usa la API HTTP del exporter (``POST /api/faults``), que llama a las
mismas funciones.

Formato (versión 1)::

    {
      "version": 1,
      "faults": {"kwok-h100-02": {"0": {"xid": 79, "ecc_dbe": 0, "thermal_since": null,
                                         "thermal_accum_s": 0.0}}},
      "xid_totals": {"kwok-h100-02|0|79": 1},
      "updated_at": 1764400000.0
    }
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

try:  # import como paquete (tests) o como script suelto (contenedor / CLI)
    from . import inventory  # type: ignore[no-redef]
except ImportError:  # pragma: no cover - depende de cómo se lance
    import inventory  # type: ignore[no-redef]

STATE_VERSION = 1

# XID que usa el laboratorio: (mnemónico, "Tenant In-Operation Action") copiados del NVIDIA Xid Catalog (XLSX
# descargable desde https://docs.nvidia.com/deploy/xid-errors/analyzing-xid-catalog.html, consultado 2026-11-29).
# El simulador publica el mnemónico en la etiqueta ``err_msg``; el texto exacto que pone dcgm-exporter en esa
# etiqueta lo decide DCGM y puede diferir (no verificado).
XID_CATALOG = {
    13: ("ROBUST_CHANNEL_GR_EXCEPTION", "RESTART_APP"),
    31: ("ROBUST_CHANNEL_FIFO_ERROR_MMU_ERR_FLT", "RESTART_APP"),
    43: ("ROBUST_CHANNEL_RESETCHANNEL_VERIF_ERROR", "IGNORE"),
    45: ("ROBUST_CHANNEL_PREEMPTIVE_REMOVAL", "WORKFLOW_XID_45"),
    48: ("ROBUST_CHANNEL_GPU_ECC_DBE", "WORKFLOW_XID_DBE"),
    63: ("INFOROM_DRAM_RETIREMENT_EVENT", "RESET_GPU_DEFERRED"),
    64: ("INFOROM_DRAM_RETIREMENT_FAILURE", "RESET_GPU"),
    74: ("NVLINK_ERROR", "WORKFLOW_NVLINK_ERR"),
    79: ("ROBUST_CHANNEL_GPU_HAS_FALLEN_OFF_THE_BUS", "CONTACT_SUPPORT"),
    92: ("EXCESSIVE_SBE_INTERRUPTS", "IGNORE"),
    94: ("ROBUST_CHANNEL_CONTAINED_ERROR", "RESTART_APP"),
    95: ("ROBUST_CHANNEL_UNCONTAINED_ERROR", "RESET_GPU"),
    119: ("GSP_RPC_TIMEOUT", "RESET_GPU"),
    120: ("GSP_ERROR", "RESET_GPU"),
}
XID_DESCRIPTIONS = {code: mnemonic for code, (mnemonic, _action) in XID_CATALOG.items()}

VALID_ACTIONS = ("xid", "ecc_dbe", "thermal", "clear")


class FaultError(ValueError):
    """Petición de inyección inválida (nodo/GPU inexistente, XID fuera de rango...)."""


def empty_state() -> dict:
    return {"version": STATE_VERSION, "faults": {}, "xid_totals": {}, "updated_at": None}


def load_state(path: str | os.PathLike | None) -> dict:
    if path is None:
        return empty_state()
    p = Path(path)
    if not p.exists():
        return empty_state()
    for attempt in range(5):
        try:
            data = json.loads(p.read_text(encoding="utf-8") or "{}")
            break
        except (json.JSONDecodeError, PermissionError):
            # Lectura durante un os.replace concurrente (Windows): reintenta.
            if attempt == 4:
                raise
            time.sleep(0.05)
    if not data:
        return empty_state()
    if data.get("version") != STATE_VERSION:
        raise FaultError(f"versión de estado no soportada: {data.get('version')!r}")
    data.setdefault("faults", {})
    data.setdefault("xid_totals", {})
    return data


def save_state(path: str | os.PathLike, state: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
    for attempt in range(10):
        try:
            os.replace(tmp, p)
            return
        except PermissionError:  # Windows: el lector tiene el fichero abierto un instante
            if attempt == 9:
                raise
            time.sleep(0.05)


def _gpu_entry(state: dict, node: str, gpu: int) -> dict:
    node_faults = state["faults"].setdefault(node, {})
    return node_faults.setdefault(
        str(gpu), {"xid": 0, "ecc_dbe": 0, "thermal_since": None, "thermal_accum_s": 0.0}
    )


def validate_target(node: str, gpu: int | None) -> None:
    spec = inventory.NODE_BY_NAME.get(node)
    if spec is None:
        known = ", ".join(sorted(inventory.NODE_BY_NAME))
        raise FaultError(f"nodo desconocido {node!r}; nodos del laboratorio: {known}")
    if gpu is not None and not (0 <= gpu < spec.model.gpus_per_node):
        raise FaultError(f"{node} tiene {spec.model.gpus_per_node} GPUs (índices 0..{spec.model.gpus_per_node - 1}); pediste {gpu}")


def apply_fault(state: dict, node: str, gpu: int | None, action: str, *, xid: int | None = None,
                count: int = 1, now: float | None = None) -> dict:
    """Aplica una acción de inyección sobre ``state`` (lo modifica y lo devuelve).

    - ``xid``: fija el último XID de la GPU (gauge ``DCGM_FI_DEV_XID_ERRORS``) y suma 1 al total por código.
    - ``ecc_dbe``: suma ``count`` errores DBE volátiles y registra XID 48 (DBE), como hace el driver.
    - ``thermal``: arranca un *HW thermal slowdown* (temperatura alta, reloj de SM a la mitad, evento ``hw_thermal``).
    - ``clear``: limpia la GPU (o todo el nodo si ``gpu`` es ``None``), como tras un reset/reboot: los contadores
      ECC volátiles vuelven a 0; los totales ``DCGM_EXP_XID_ERRORS_TOTAL`` se conservan (son del exporter).
    """
    now = time.time() if now is None else now
    if action not in VALID_ACTIONS:
        raise FaultError(f"acción {action!r} no válida; usa una de {VALID_ACTIONS}")
    validate_target(node, gpu)
    if action != "clear" and gpu is None:
        gpu = 0
    if action == "xid":
        if xid is None or not (1 <= int(xid) <= 1023):
            raise FaultError(f"XID inválido: {xid!r} (entero positivo)")
        _record_xid(state, node, gpu, int(xid))
    elif action == "ecc_dbe":
        if count < 1:
            raise FaultError("count debe ser >= 1")
        entry = _gpu_entry(state, node, gpu)
        entry["ecc_dbe"] = int(entry.get("ecc_dbe", 0)) + int(count)
        _record_xid(state, node, gpu, 48)
    elif action == "thermal":
        entry = _gpu_entry(state, node, gpu)
        if entry.get("thermal_since") is None:
            entry["thermal_since"] = now
    elif action == "clear":
        node_faults = state["faults"].get(node, {})
        if gpu is None:
            state["faults"].pop(node, None)
        else:
            node_faults.pop(str(gpu), None)
            if not node_faults:
                state["faults"].pop(node, None)
    state["updated_at"] = now
    return state


def _record_xid(state: dict, node: str, gpu: int, xid: int) -> None:
    entry = _gpu_entry(state, node, gpu)
    entry["xid"] = xid
    key = f"{node}|{gpu}|{xid}"
    state["xid_totals"][key] = int(state["xid_totals"].get(key, 0)) + 1


def gpu_fault(state: dict, node: str, gpu: int) -> dict | None:
    return state.get("faults", {}).get(node, {}).get(str(gpu))


def thermal_seconds(entry: dict | None, now: float) -> float:
    """Segundos acumulados de *thermal throttling* (para el contador de violaciones)."""
    if not entry:
        return 0.0
    acc = float(entry.get("thermal_accum_s", 0.0))
    since = entry.get("thermal_since")
    if since is not None:
        acc += max(0.0, now - float(since))
    return acc


def clear_all(state: dict, now: float | None = None) -> dict:
    state["faults"] = {}
    state["updated_at"] = time.time() if now is None else now
    return state
