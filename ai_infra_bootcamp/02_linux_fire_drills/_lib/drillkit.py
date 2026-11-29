"""Utilidades de los check.py de los fire drills (se ejecutan en el HOST, solo stdlib).

Cada check informa del SÍNTOMA que sigue presente, nunca de la causa (no hace spoiler).
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

_failures: list[str] = []


def docker(*args: str, timeout: float = 30, check: bool = False) -> subprocess.CompletedProcess:
    env = dict(os.environ, MSYS_NO_PATHCONV="1")  # Git Bash no debe traducir rutas /proc, /sys...
    return subprocess.run(["docker", *args], capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=timeout, env=env, check=check)


def sh(container: str, script: str, timeout: float = 30) -> str:
    """Ejecuta `sh -c script` dentro del contenedor y devuelve stdout (cadena vacía si falla)."""
    r = docker("exec", container, "sh", "-c", script, timeout=timeout)
    return r.stdout.strip()


def running(container: str) -> bool:
    r = docker("inspect", "-f", "{{.State.Running}}", container)
    return r.stdout.strip() == "true"


def http(url: str, method: str = "GET", data: bytes | None = None, timeout: float = 5.0) -> tuple[int, str, float]:
    """(status, cuerpo, segundos). status 0 = sin respuesta (timeout, conexión rechazada...)."""
    t0 = time.perf_counter()
    req = urllib.request.Request(url, data=data, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", "replace"), time.perf_counter() - t0
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace"), time.perf_counter() - t0
    except Exception as e:  # noqa: BLE001 - cualquier fallo de red cuenta como "sin respuesta"
        return 0, f"{type(e).__name__}: {e}", time.perf_counter() - t0


def load(url: str, n: int, concurrency: int, timeout: float = 10.0) -> list[tuple[int, str, float]]:
    """n peticiones GET con `concurrency` clientes a la vez."""
    with cf.ThreadPoolExecutor(concurrency) as ex:
        return list(ex.map(lambda _: http(url, timeout=timeout), range(n)))


def wait_until(pred, timeout: float, every: float = 0.5) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(every)
    return False


def expect(ok: bool, good: str, bad: str) -> bool:
    print(("  ✅ " + good) if ok else ("  ❌ " + bad))
    if not ok:
        _failures.append(bad)
    return ok


def finish(drill: str) -> None:
    if _failures:
        print(f"\n❌ {drill}: todavía no está arreglado ({len(_failures)} comprobación(es) fallan).")
        sys.exit(1)
    print(f"\n✅ {drill}: ¡arreglado! Escribe el post-mortem (causa raíz, mitigación, arreglo permanente, cómo detectarlo antes).")
    sys.exit(0)


def require_running(*containers: str) -> None:
    missing = [c for c in containers if not running(c)]
    if missing:
        print(f"❌ No están en marcha: {', '.join(missing)}. Lanza antes: ./drill.sh start <NN>")
        sys.exit(2)


def jdump(obj) -> str:
    return json.dumps(obj, ensure_ascii=False)
