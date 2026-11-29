#!/usr/bin/env python3
"""Simulador de dcgm-exporter para el laboratorio B5.4 (solo stdlib, Python 3.10+).

Publica ``/metrics`` en el formato de exposición de texto de Prometheus para las 48 GPUs simuladas del
inventario (``inventory.py``), con nombres de métrica y etiquetas de dcgm-exporter. Los VALORES son sintéticos
(deterministas a partir de ``--seed``): no son mediciones de ninguna GPU.

Esquemas de nombres (``--schema``):

- ``current`` (por defecto): nombres y unidades de dcgm-exporter 4.9.0 (release "Latest" del 2026-11-06), que
  "renames default metrics and labels, changes some units": los campos que DCGM 4.7 depreca pasan a su nombre nuevo
  (``DCGM_FI_DEV_GPU_UTIL_RATIO`` 0-1, ``DCGM_FI_DEV_GPU_TEMP_CELSIUS``, ``DCGM_FI_DEV_SM_CLOCK_HERTZ`` en Hz,
  ``DCGM_FI_DEV_BOARD_POWER_WATTS``, ``DCGM_FI_DEV_XID_ERROR``...). Fuentes: notas de la release
  https://github.com/NVIDIA/dcgm-exporter/releases/tag/4.9.0 y su ``etc/default-counters.csv``.
- ``legacy`` (``--legacy-names``): nombres "configurados" de dcgm-exporter <= 4.8.4, los que todavía usan muchos
  dashboards y alertas (``DCGM_FI_DEV_GPU_UTIL`` en %, ``DCGM_FI_DEV_GPU_TEMP``, ``DCGM_FI_DEV_XID_ERRORS``...).
  Fuente: https://docs.nvidia.com/datacenter/dcgm/latest/reference/dcgm-exporter-metrics.html

``DCGM_FI_DEV_ECC_DBE_VOL_TOTAL`` y las métricas ``DCGM_EXP_*`` no cambian de nombre en 4.9.0 (filas opcionales
del CSV).

Etiquetas por GPU (verificadas en el código de 4.9.0, ``internal/pkg/rendermetrics/render_metrics.go``): ``gpu``,
``UUID``, ``pci_bus_id``, ``device``, ``modelName`` y ``hostname`` (``Hostname`` pasó a ``hostname`` en
4.6.0-4.8.3). El XID (campo 230) lleva además ``err_code`` y ``err_msg`` (``gpu_collector.go`` los añade por ID de
campo, así que siguen con el nombre nuevo). ``hostname`` = nombre del nodo KWOK.

Endpoints: ``GET /metrics``, ``GET /healthz``, ``GET /api/state``, ``POST /api/faults`` (JSON
``{"node": ..., "gpu": 0, "action": "xid|ecc_dbe|thermal|clear", "xid": 79}``).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import faultstate  # noqa: E402
import inventory  # noqa: E402

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"
CLOCK_EVENT_WINDOW_MS = 30000  # valor del laboratorio para la etiqueta window_size_in_ms (no es un default verificado)
THERMAL_TEMP_C = 92.0          # ilustrativo: temperatura durante el HW thermal slowdown simulado

SCHEMAS = ("current", "legacy")

# (clave interna) -> {esquema: (nombre, tipo, HELP, factor de escala sobre el valor interno en %, MHz, W, C, s)}
FAMILIES = {
    "sm_clock": {
        "legacy": ("DCGM_FI_DEV_SM_CLOCK", "gauge", "SM clock frequency (in MHz).", 1.0),
        "current": ("DCGM_FI_DEV_SM_CLOCK_HERTZ", "gauge", "SM clock frequency in hertz.", 1e6),
    },
    "gpu_temp": {
        "legacy": ("DCGM_FI_DEV_GPU_TEMP", "gauge", "GPU temperature (in C).", 1.0),
        "current": ("DCGM_FI_DEV_GPU_TEMP_CELSIUS", "gauge", "GPU temperature (in C).", 1.0),
    },
    "power": {
        "legacy": ("DCGM_FI_DEV_POWER_USAGE", "gauge", "Power draw (in W).", 1.0),
        "current": ("DCGM_FI_DEV_BOARD_POWER_WATTS", "gauge", "Power draw (in W).", 1.0),
    },
    "gpu_util": {
        "legacy": ("DCGM_FI_DEV_GPU_UTIL", "gauge", "GPU utilization (in %).", 1.0),
        "current": ("DCGM_FI_DEV_GPU_UTIL_RATIO", "gauge", "GPU utilization as a ratio.", 0.01),
    },
    "mem_copy_util": {
        "legacy": ("DCGM_FI_DEV_MEM_COPY_UTIL", "gauge", "Memory utilization (in %).", 1.0),
        "current": ("DCGM_FI_DEV_MEMORY_UTIL_RATIO", "gauge", "Memory utilization as a ratio.", 0.01),
    },
    "xid": {
        "legacy": ("DCGM_FI_DEV_XID_ERRORS", "gauge", "Value of the last XID error encountered.", 1.0),
        "current": ("DCGM_FI_DEV_XID_ERROR", "gauge", "Value of the last XID error encountered.", 1.0),
    },
    "ecc_dbe": {
        "legacy": ("DCGM_FI_DEV_ECC_DBE_VOL_TOTAL", "counter", "Total number of double-bit volatile ECC errors.", 1.0),
        "current": ("DCGM_FI_DEV_ECC_DBE_VOL_TOTAL", "counter", "Total number of double-bit volatile ECC errors.", 1.0),
    },
    # DCGM field 241: "Thermal Violation time in ns" (field reference de DCGM 4.7); en 4.9.0 el exporter ofrece
    # DCGM_FI_DEV_GPU_THERMAL_THROTTLE_SECONDS_TOTAL (campo 1618, segundos). Ambas son filas opcionales del CSV.
    "thermal_violation": {
        "legacy": ("DCGM_FI_DEV_THERMAL_VIOLATION", "counter", "Throttling duration due to thermal constraints (lab: ns, DCGM field 241).", 1e9),
        "current": ("DCGM_FI_DEV_GPU_THERMAL_THROTTLE_SECONDS_TOTAL", "counter", "Time below application clocks due to thermal policy in seconds.", 1.0),
    },
}
EXP_XID_TOTAL = ("DCGM_EXP_XID_ERRORS_TOTAL", "counter", "Total XID errors observed since the counter was last reset.")
EXP_CLOCK_EVENTS = ("DCGM_EXP_CLOCK_EVENTS_COUNT", "gauge", "Clock events observed during the configured time window.")


def _esc(value: str) -> str:
    return str(value).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _labels(d: dict) -> str:
    return "{" + ",".join(f'{k}="{_esc(v)}"' for k, v in d.items()) + "}"


def _fmt(v: float) -> str:
    if float(v).is_integer():
        return str(int(v))
    return f"{v:.6g}"


def gpu_labels(g: inventory.GpuSpec) -> dict:
    return {
        "gpu": str(g.index),
        "UUID": g.uuid,
        "pci_bus_id": g.pci_bus_id,
        "device": g.device,
        "modelName": g.model.model_name,
        "hostname": g.node,
    }


def synth_values(seed: int, g: inventory.GpuSpec, tick: int) -> dict:
    """Valores sintéticos deterministas (seed, nodo, GPU, tick). Rangos ilustrativos, ver inventory.py."""
    rng = random.Random(f"{seed}|{g.node}|{g.index}|{tick}")
    m = g.model
    util = rng.uniform(*m.util_range_pct)
    return {
        "gpu_util": round(util),
        "mem_copy_util": round(util * rng.uniform(0.35, 0.65)),
        "gpu_temp": round(rng.uniform(52.0, 71.0)),
        "power": round(rng.uniform(*m.power_range_w), 1),
        "sm_clock": m.max_sm_clock_mhz - 15 * rng.randint(0, 6),
    }


def render_metrics(state: dict, *, now: float, seed: int = 42, schema: str = "current",
                   tick_seconds: float = 15.0) -> str:
    if schema not in SCHEMAS:
        raise ValueError(f"schema desconocido: {schema}")
    tick = int(now // tick_seconds) if tick_seconds > 0 else 0
    series: dict[str, list[str]] = {k: [] for k in FAMILIES}
    exp_xid: list[str] = []
    exp_clock: list[str] = []

    for g in inventory.all_gpus():
        lab = gpu_labels(g)
        fault = faultstate.gpu_fault(state, g.node, g.index) or {}
        xid = int(fault.get("xid", 0))
        off_bus = xid == 79
        throttled = fault.get("thermal_since") is not None
        vals = synth_values(seed, g, tick)
        if throttled:
            # HW Thermal Slowdown: nvidia-smi documenta que reduce el reloj a la mitad o más.
            vals["gpu_temp"] = THERMAL_TEMP_C
            vals["sm_clock"] = vals["sm_clock"] // 2
            vals["gpu_util"] = min(100, vals["gpu_util"])

        if not off_bus:
            # Con XID 79 el driver ya no alcanza la GPU por PCIe: el simulador deja de publicar sus lecturas
            # (las series desaparecen), salvo el XID. Simplificación del laboratorio.
            for key in ("sm_clock", "gpu_temp", "power", "gpu_util", "mem_copy_util"):
                name, _t, _h, scale = FAMILIES[key][schema]
                series[key].append(f"{name}{_labels(lab)} {_fmt(vals[key] * scale)}")
            ecc_name, _t, _h, _s = FAMILIES["ecc_dbe"][schema]
            series["ecc_dbe"].append(f"{ecc_name}{_labels(lab)} {int(fault.get('ecc_dbe', 0))}")
            tv_name, _t, _h, tv_scale = FAMILIES["thermal_violation"][schema]
            series["thermal_violation"].append(
                f"{tv_name}{_labels(lab)} {_fmt(round(faultstate.thermal_seconds(fault, now) * tv_scale, 3))}")
            if throttled:
                exp_clock.append(f"{EXP_CLOCK_EVENTS[0]}{_labels({**lab, 'clock_event': 'hw_thermal', 'window_size_in_ms': str(CLOCK_EVENT_WINDOW_MS)})} "
                                 f"{int(CLOCK_EVENT_WINDOW_MS // 1000)}")
            else:
                exp_clock.append(f"{EXP_CLOCK_EVENTS[0]}{_labels({**lab, 'window_size_in_ms': str(CLOCK_EVENT_WINDOW_MS)})} 0")

        xid_name, _t, _h, _s = FAMILIES["xid"][schema]
        err_msg = faultstate.XID_DESCRIPTIONS.get(xid, "") if xid else ""
        series["xid"].append(f"{xid_name}{_labels({**lab, 'err_code': str(xid), 'err_msg': err_msg})} {xid}")

    for key, total in sorted(state.get("xid_totals", {}).items()):
        node, gpu, code = key.split("|")
        spec = inventory.NODE_BY_NAME.get(node)
        if spec is None:
            continue
        g = inventory.gpus_of(spec)[int(gpu)]
        exp_xid.append(f"{EXP_XID_TOTAL[0]}{_labels({**gpu_labels(g), 'xid': code})} {int(total)}")

    out: list[str] = []
    for key, rows in series.items():
        name, mtype, help_text, _s = FAMILIES[key][schema]
        out.append(f"# HELP {name} {help_text}")
        out.append(f"# TYPE {name} {mtype}")
        out.extend(rows)
    for (name, mtype, help_text), rows in ((EXP_XID_TOTAL, exp_xid), (EXP_CLOCK_EVENTS, exp_clock)):
        out.append(f"# HELP {name} {help_text}")
        out.append(f"# TYPE {name} {mtype}")
        out.extend(rows)
    return "\n".join(out) + "\n"


class SimulatorServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, addr, handler, *, state_file: str | None, seed: int, schema: str, tick_seconds: float):
        super().__init__(addr, handler)
        self.state_file = state_file
        self.seed = seed
        self.schema = schema
        self.tick_seconds = tick_seconds
        self.lock = threading.Lock()
        self.memory_state = faultstate.empty_state()

    def read_state(self) -> dict:
        if self.state_file:
            return faultstate.load_state(self.state_file)
        return self.memory_state

    def write_state(self, state: dict) -> None:
        if self.state_file:
            faultstate.save_state(self.state_file, state)
        else:
            self.memory_state = state


class Handler(BaseHTTPRequestHandler):
    server: SimulatorServer
    server_version = "gpu-fault-simulator/1.0"

    def log_message(self, fmt, *args):  # silencio salvo errores: el scrape cada 15 s ensucia el log
        if os.environ.get("SIM_ACCESS_LOG"):
            super().log_message(fmt, *args)

    def _send(self, code: int, body: str, ctype: str = "application/json") -> None:
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/metrics":
            with self.server.lock:
                state = self.server.read_state()
            body = render_metrics(state, now=time.time(), seed=self.server.seed, schema=self.server.schema,
                                  tick_seconds=self.server.tick_seconds)
            self._send(200, body, CONTENT_TYPE)
        elif path == "/healthz":
            self._send(200, "ok\n", "text/plain; charset=utf-8")
        elif path == "/api/state":
            with self.server.lock:
                state = self.server.read_state()
            self._send(200, json.dumps(state, indent=2, sort_keys=True))
        else:
            self._send(404, json.dumps({"error": "not found"}))

    def do_POST(self):  # noqa: N802
        if self.path.split("?", 1)[0] != "/api/faults":
            self._send(404, json.dumps({"error": "not found"}))
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length) or b"{}")
            node = req.get("node")
            if node == "*" and req.get("action") == "clear":
                with self.server.lock:
                    state = faultstate.clear_all(self.server.read_state())
                    self.server.write_state(state)
            else:
                gpu = req.get("gpu")
                with self.server.lock:
                    state = faultstate.apply_fault(
                        self.server.read_state(), node, None if gpu is None else int(gpu), req.get("action"),
                        xid=req.get("xid"), count=int(req.get("count", 1)))
                    self.server.write_state(state)
        except (faultstate.FaultError, ValueError, TypeError) as e:
            self._send(400, json.dumps({"error": str(e)}))
            return
        self._send(200, json.dumps({"ok": True, "faults": state["faults"]}, sort_keys=True))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Simulador de dcgm-exporter (métricas sintéticas) para el lab B5.4")
    p.add_argument("--host", default=os.environ.get("SIM_HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.environ.get("SIM_PORT", "9400")),
                   help="9400 es el puerto por defecto de dcgm-exporter")
    p.add_argument("--state-file", default=os.environ.get("SIM_STATE_FILE"),
                   help="JSON compartido con inject_fault.py; sin él, el estado vive en memoria (usa la API HTTP)")
    p.add_argument("--seed", type=int, default=int(os.environ.get("SIM_SEED", "42")))
    p.add_argument("--schema", choices=SCHEMAS, default=os.environ.get("SIM_SCHEMA", "current"),
                   help="current = nombres de dcgm-exporter 4.9.0 (por defecto); legacy = nombres <= 4.8.4")
    p.add_argument("--legacy-names", dest="schema", action="store_const", const="legacy",
                   help="atajo de --schema legacy (dashboards/alertas antiguos)")
    p.add_argument("--tick-seconds", type=float, default=float(os.environ.get("SIM_TICK_SECONDS", "15")),
                   help="cada cuánto cambian los valores sintéticos; 0 = valores fijos")
    p.add_argument("--render-once", action="store_true", help="imprime /metrics una vez y sale (sin servidor)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.render_once:
        state = faultstate.load_state(args.state_file) if args.state_file else faultstate.empty_state()
        sys.stdout.write(render_metrics(state, now=time.time(), seed=args.seed, schema=args.schema,
                                        tick_seconds=args.tick_seconds))
        return 0
    srv = SimulatorServer((args.host, args.port), Handler, state_file=args.state_file, seed=args.seed,
                          schema=args.schema, tick_seconds=args.tick_seconds)
    print(f"[gpu-fault-simulator] escuchando en http://{args.host}:{srv.server_address[1]}/metrics "
          f"(schema={args.schema}, seed={args.seed}, state={'file' if args.state_file else 'memory'})", flush=True)
    try:
        srv.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
