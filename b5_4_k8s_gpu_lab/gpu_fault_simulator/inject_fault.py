#!/usr/bin/env python3
"""Inyecta fallos en el simulador de dcgm-exporter del laboratorio B5.4 (solo stdlib).

Dos modos de transporte:

- ``--state-file PATH``: modifica el JSON compartido que lee ``exporter.py --state-file PATH`` (local, smoke test).
- ``--url URL``: llama a ``POST URL/api/faults`` (clúster, tras ``kubectl port-forward``).

Ejemplos::

    python inject_fault.py --url http://127.0.0.1:9400 --node kwok-h100-02 --xid 79
    python inject_fault.py --url http://127.0.0.1:9400 --node kwok-h100-03 --gpu 5 --ecc-dbe
    python inject_fault.py --url http://127.0.0.1:9400 --node kwok-l40s-01 --gpu 2 --thermal-throttle
    python inject_fault.py --url http://127.0.0.1:9400 --node kwok-h100-02 --clear
    python inject_fault.py --url http://127.0.0.1:9400 --clear-all
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import faultstate  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Inyecta XID / ECC DBE / thermal throttling en el simulador DCGM")
    tgt = p.add_mutually_exclusive_group()
    tgt.add_argument("--state-file", default=os.environ.get("SIM_STATE_FILE"), help="JSON compartido con exporter.py")
    tgt.add_argument("--url", default=os.environ.get("SIM_URL"), help="URL base del exporter, p. ej. http://127.0.0.1:9400")
    p.add_argument("--node", help="nodo KWOK, p. ej. kwok-h100-02")
    p.add_argument("--gpu", type=int, default=None, help="índice de GPU (por defecto 0; con --clear, todo el nodo)")
    p.add_argument("--count", type=int, default=1, help="número de errores DBE a sumar con --ecc-dbe")
    act = p.add_mutually_exclusive_group(required=True)
    act.add_argument("--xid", type=int, help="código XID a inyectar (p. ej. 79, 48, 74, 95)")
    act.add_argument("--ecc-dbe", action="store_true", help="suma errores ECC DBE volátiles (+ XID 48)")
    act.add_argument("--thermal-throttle", action="store_true", help="HW thermal slowdown: temp alta, reloj /2")
    act.add_argument("--clear", action="store_true", help="limpia los fallos del nodo (o de --gpu)")
    act.add_argument("--clear-all", action="store_true", help="limpia todos los fallos de todos los nodos")
    return p


def _action(args) -> tuple[str, dict]:
    if args.xid is not None:
        return "xid", {"xid": args.xid}
    if args.ecc_dbe:
        return "ecc_dbe", {"count": args.count}
    if args.thermal_throttle:
        return "thermal", {}
    return "clear", {}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.state_file and not args.url:
        print("[ERROR] indica --state-file o --url (o las variables SIM_STATE_FILE / SIM_URL)", file=sys.stderr)
        return 2
    if not args.clear_all and not args.node:
        print("[ERROR] falta --node (o usa --clear-all)", file=sys.stderr)
        return 2
    action, extra = _action(args)
    node = "*" if args.clear_all else args.node

    if args.url:
        body = {"node": node, "action": action, **extra}
        if args.gpu is not None:
            body["gpu"] = args.gpu
        req = urllib.request.Request(args.url.rstrip("/") + "/api/faults", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                print(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            print(f"[ERROR] el simulador rechazó la petición ({e.code}): {e.read().decode('utf-8', 'replace')}",
                  file=sys.stderr)
            return 1
        except urllib.error.URLError as e:
            print(f"[ERROR] no se pudo conectar con {args.url}: {e.reason}. ¿Está el exporter arrancado / el "
                  f"port-forward activo?", file=sys.stderr)
            return 1
        return 0

    try:
        state = faultstate.load_state(args.state_file)
        if args.clear_all:
            faultstate.clear_all(state)
        else:
            faultstate.apply_fault(state, node, args.gpu, action, xid=extra.get("xid"), count=extra.get("count", 1))
        faultstate.save_state(args.state_file, state)
    except faultstate.FaultError as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        return 1
    print(json.dumps({"ok": True, "faults": state["faults"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
