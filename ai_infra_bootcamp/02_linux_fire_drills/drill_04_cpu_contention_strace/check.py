"""Check del drill 04 (se ejecuta en el host con ./drill.sh check 04)."""
import time

from drillkit import expect, finish, http, require_running, sh, wait_until

C, BASE = "drill04-app", "http://127.0.0.1:18104"
require_running(C)
wait_until(lambda: http(BASE + "/health", timeout=3)[0] == 200, 15)

code, _, secs = http(BASE + "/report", timeout=3)
expect(code == 200, f"/report responde 200 ({secs:.2f} s)", "/report no responde en 3 s")

# Simula otro reinicio abrupto a mitad de un informe (lo mismo que ocurrió en el incidente).
sh(C, "echo 4242 > /var/lib/reports/report.lock")
code, _, secs = http(BASE + "/report", timeout=3)
expect(code == 200, "tras otro reinicio abrupto simulado, /report sigue respondiendo",
       "tras simular otro reinicio abrupto a mitad de un informe, /report vuelve a colgarse")


def cpu_seconds(pid):
    fields = sh(C, f"cat /proc/{pid}/stat").rsplit(")", 1)[-1].split()
    return (int(fields[11]) + int(fields[12])) / 100.0  # utime + stime (ticks de 1/100 s)


pid = sh(C, "cat /run/drill-app.pid")
c0, t0 = cpu_seconds(pid), time.time()
time.sleep(3)
use = (cpu_seconds(pid) - c0) / (time.time() - t0)
expect(use < 0.2, f"en reposo el servicio no consume CPU ({use:.0%})", f"en reposo el servicio consume {use:.0%} de CPU")
finish("drill 04")
