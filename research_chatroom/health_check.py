#!/usr/bin/env python3
"""Chequeo de salud (cada 2 h por temporizador): API de Anthropic, ledger de 40 EUR, disco, Docker, GPU de pago en Scaleway y validaciones recientes.

    python research_chatroom/health_check.py            # imprime JSON; exit 0 = OK, 1 = WARN, 2 = FAIL
Si hay WARN/FAIL, el manager levanta UN subagente Opus que diagnostica y arregla (ver OFFLINE_PROGRAM.md). Nunca imprime claves ni rutas de credenciales.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research_chatroom.orchestrator import build_anthropic_client  # noqa: E402
from research_chatroom.session_budget import get_ledger, remaining  # noqa: E402

STATE = ROOT / "research_chatroom" / "room_state"
SCW_ZONE = "fr-par-2"          # se consulta por ORGANIZACION (cada tanda crea su propio proyecto)
# Credenciales de Scaleway: variables SCW_* del entorno o, si no, un fichero con lineas `SCW_NOMBRE = "valor"` indicado en SCW_ENV_FILE (fuera del repositorio).
SCRATCH = Path(os.environ["SCW_ENV_FILE"]) if os.environ.get("SCW_ENV_FILE") else Path("/nonexistent")
checks: list[dict] = []


def add(name: str, level: str, detail) -> None:
    checks.append({"check": name, "level": level, "detail": detail})


def ledger_check():
    led = get_ledger()
    lvl = "FAIL" if led.should_hard_kill() else "WARN" if led.should_soft_stop() else "OK"
    add("ledger_40eur", lvl, {"spent_eur": round(led.total_eur, 3), "cap_eur": led.max_eur, "remaining_before_kill_eur": round(remaining(led), 3), "calls": led.calls})
    return led


def api_check(led):
    """Llamada minima (Haiku, 8 tokens) que se contabiliza en el ledger: verifica clave, red y facturacion."""
    t0 = time.time()
    try:
        c = build_anthropic_client()
        r = c.messages.create(model="claude-haiku-5-5", max_tokens=8, messages=[{"role": "user", "content": "Reply with the single word: ok"}])
        cost = led.record_usage(r.usage)
        dt_s = time.time() - t0
        add("anthropic_api", "WARN" if dt_s > 20 else "OK", {"latency_s": round(dt_s, 1), "reply": (r.content[0].text if r.content else "")[:20], "cost_eur": round(cost, 6)})
    except Exception as e:  # noqa: BLE001
        add("anthropic_api", "FAIL", f"{type(e).__name__}: {str(e)[:200]}")


def disk_check():
    for drv, warn, fail in (("D:\\", 12, 6), ("C:\\", 2, 1)):
        free = shutil.disk_usage(drv).free / 2**30
        add(f"disk_{drv[0]}", "FAIL" if free < fail else "WARN" if free < warn else "OK", {"free_gib": round(free, 1)})


def docker_check():
    try:
        r = subprocess.run(["docker", "ps", "--format", "{{.Names}}|{{.RunningFor}}"], capture_output=True, text=True, timeout=25)
        if r.returncode != 0:
            add("docker", "INFO", "docker no responde (Docker Desktop parado: normal si no hay trabajo local)")
            return
        rows = [l for l in r.stdout.splitlines() if l.strip()]
        long_ = [x for x in rows if re.search(r"(\d+) hours|About an hour", x)]
        add("docker", "WARN" if long_ else "OK", {"running": rows[:5], "long_running": long_[:3]})
    except Exception as e:  # noqa: BLE001
        add("docker", "INFO", f"{type(e).__name__}: {str(e)[:120]}")


def scaleway_check():
    """GPU de pago: servidores vivos del proyecto de la tanda (solo lectura). Una H100 viva > 150 min es sospechosa (tope duro de la Tanda 2: 143 min)."""
    key = os.environ.get("SCW_SECRET_KEY", "")
    if not key and SCRATCH.exists():
        m = re.search(r'SCW_SECRET_KEY\s*=\s*[\'"]([^\'"]+)[\'"]', SCRATCH.read_text(encoding="utf-8", errors="replace"))
        key = m.group(1) if m else ""
    if not key:
        add("scaleway_servers", "WARN", "sin credencial (SCW_SECRET_KEY en el entorno o fichero del scratchpad): NO se pudo comprobar si hay una GPU de pago viva")
        return
    org = os.environ.get("SCW_DEFAULT_ORGANIZATION_ID", "")
    if not org and SCRATCH.exists():
        mo = re.search(r'SCW_DEFAULT_ORGANIZATION_ID\s*=\s*[\'"]([^\'"]+)[\'"]', SCRATCH.read_text(encoding="utf-8", errors="replace"))
        org = mo.group(1) if mo else ""
    if not org:
        add("scaleway_servers", "WARN", "sin SCW_DEFAULT_ORGANIZATION_ID: NO se pudo comprobar si hay una GPU de pago viva")
        return
    try:
        req = urllib.request.Request(f"https://api.scaleway.com/instance/v1/zones/{SCW_ZONE}/servers?organization={org}&per_page=50", headers={"X-Auth-Token": key})
        servers = json.loads(urllib.request.urlopen(req, timeout=25).read().decode("utf-8")).get("servers", [])
        rows = []
        for s in servers:
            age = (dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(s["creation_date"].replace("Z", "+00:00"))).total_seconds() / 60
            rows.append({"name": s["name"], "state": s["state"], "age_min": round(age)})
        # sondeo cada 2 h; tope duro de la tanda = 143 min: >150 min o `stopped` (sigue facturando) = FAIL; >125 min = WARN
        lvl = "FAIL" if any(r["age_min"] > 150 or r["state"] == "stopped" for r in rows) else "WARN" if any(r["age_min"] > 125 for r in rows) else "OK"
        add("scaleway_servers", lvl, {"alive": rows})
    except Exception as e:  # noqa: BLE001
        add("scaleway_servers", "WARN", f"{type(e).__name__}: {str(e)[:150]}")


def validations_check():
    d = STATE / "validations"
    files = sorted(d.glob("*.json")) if d.exists() else []
    recent = []
    for f in files[-6:]:
        try:
            j = json.loads(f.read_text(encoding="utf-8"))
            recent.append({"file": f.name, "verdict": j["result"].get("verdict"), "cost_eur": j.get("cost_eur")})
        except Exception:  # noqa: BLE001
            recent.append({"file": f.name, "verdict": "unreadable"})
    latest: dict[str, dict] = {}                      # una validacion repetida de la misma fase sustituye a la anterior
    for r in recent:
        latest[re.sub(r"_r\d+(?=\.json$)", "", re.sub(r"^\d{8}_\d{6}_", "", r["file"]))] = r       # `_r2` = segunda ronda de la misma fase
    bad = [r for r in latest.values() if r["verdict"] in ("REJECT", "UNPARSEABLE", "unreadable")]
    add("validations", "WARN" if bad else "OK", {"count": len(files), "last": recent[-3:]})


def main() -> int:
    led = ledger_check()
    if not led.should_hard_kill():
        api_check(led)
    else:
        add("anthropic_api", "WARN", "no se llama a la API: presupuesto agotado")
    disk_check()
    docker_check()
    scaleway_check()
    validations_check()
    worst = "FAIL" if any(c["level"] == "FAIL" for c in checks) else "WARN" if any(c["level"] == "WARN" for c in checks) else "OK"
    out = {"status": worst, "time": dt.datetime.now().isoformat(timespec="seconds"), "checks": checks}
    (STATE / "health").mkdir(parents=True, exist_ok=True)
    (STATE / "health" / f"{dt.datetime.now():%Y%m%d_%H%M%S}.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return {"OK": 0, "WARN": 1, "FAIL": 2}[worst]


if __name__ == "__main__":
    sys.exit(main())
