"""Check del drill 06 (se ejecuta en el host con ./drill.sh check 06)."""
import time

from drillkit import docker, expect, finish, http, require_running, sh, wait_until

C, URL = "drill06-app", "http://127.0.0.1:18106/health"
require_running(C)
expect(wait_until(lambda: http(URL, timeout=3)[0] == 200, 15), "/health responde", "/health no responde")

print("  … dejando funcionar el servicio 6 s")
time.sleep(6)
zombies = sh(C, "ps -eo stat= | grep -c '^Z' || true")
expect(zombies == "0", "no hay procesos <defunct>", f"hay {zombies} procesos <defunct> en el contenedor")

t0 = time.time()
docker("stop", "-t", "10", C, timeout=30)
stop_s = time.time() - t0
exit_code = docker("inspect", "-f", "{{.State.ExitCode}}", C).stdout.strip()
expect(stop_s < 3, f"docker stop termina en {stop_s:.1f} s", f"docker stop tarda {stop_s:.1f} s (exit code {exit_code})")
docker("start", C, timeout=30)
expect(wait_until(lambda: http(URL, timeout=3)[0] == 200, 20), "tras volver a arrancar, /health responde",
       "tras volver a arrancar, /health no responde")
finish("drill 06")
