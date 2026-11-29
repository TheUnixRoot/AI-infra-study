"""Check del drill 02 (se ejecuta en el host con ./drill.sh check 02)."""
import re

from drillkit import expect, finish, http, load, require_running, sh, wait_until

C, BASE = "drill02-app", "http://127.0.0.1:18102"
require_running(C)
if not expect(wait_until(lambda: http(BASE + "/health", timeout=2)[0] == 200, 15),
              "la API responde en /health", "la API no responde en /health"):
    finish("drill 02")

pid = sh(C, "cat /run/drill-app.pid")
limits = sh(C, f"cat /proc/{pid}/limits")
m = re.search(r"Max open files\s+(\d+)", limits)
expect(m is not None and int(m.group(1)) <= 128, "los límites del proceso no se han tocado",
       "el límite de ficheros abiertos del proceso ha cambiado: arregla la causa, no el síntoma")

print("  … 1.500 peticiones con 8 clientes concurrentes")
res = load(BASE + "/api/item/42", 1500, 8, timeout=5)
bad = [r for r in res if r[0] != 200]
expect(not bad, "1.500/1.500 respuestas 200",
       f"{len(bad)}/1500 peticiones fallaron (p. ej. HTTP {bad[0][0] or 'sin respuesta'})" if bad else "")

pid2 = sh(C, "cat /run/drill-app.pid")
fds = sh(C, f"ls /proc/{pid2}/fd 2>/dev/null | wc -l")
expect(pid2 == pid, "el servicio no se ha reiniciado durante la carga", "el servicio se reinició durante la carga")
expect(fds.isdigit() and int(fds) < 40, "el proceso mantiene un uso de recursos del SO estable",
       "el proceso sigue acumulando recursos del SO tras la carga")
finish("drill 02")
