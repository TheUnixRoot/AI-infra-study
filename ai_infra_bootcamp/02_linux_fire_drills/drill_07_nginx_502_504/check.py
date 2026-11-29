"""Check del drill 07 (se ejecuta en el host con ./drill.sh check 07)."""
import collections
import concurrent.futures as cf
import json

from drillkit import expect, finish, http, require_running, sh, wait_until

PROXY, BACK, BASE = "drill07-proxy", "drill07-backend", "http://127.0.0.1:18107"
require_running(PROXY, BACK)
expect(wait_until(lambda: http(BASE + "/nginx-health", timeout=3)[0] == 200, 15),
       "nginx responde", "nginx no responde en el puerto 18107")
expect("nginx" in sh(PROXY, "cat /proc/1/cmdline /proc/*/comm 2>/dev/null | tr '\\0' ' '"),
       "el tráfico sigue pasando por nginx", "nginx no está en marcha en el contenedor del proxy")

code, body, secs = http(BASE + "/api/report", timeout=15)
try:
    duration = json.loads(body).get("duration_s", 0) if code == 200 else 0
except ValueError:
    duration = 0
expect(code != 200 or duration >= 1.4, "/api/report sigue haciendo su trabajo (~1,5 s)",
       "/api/report ya no hace su trabajo: no vale quitar la espera del informe")

paths = ["/api/report" if i % 3 == 0 else "/api/fast" for i in range(300)]
print("  … 300 peticiones con 20 clientes concurrentes")
with cf.ThreadPoolExecutor(20) as ex:
    res = list(ex.map(lambda p: http(BASE + p, timeout=15), paths))
codes = collections.Counter(r[0] for r in res)
errors = sum(n for c, n in codes.items() if c != 200)
detail = ", ".join(f"{c or 'sin respuesta'}×{n}" for c, n in sorted(codes.items()) if c != 200)
expect(errors == 0, "300/300 respuestas 200 bajo carga", f"{errors}/300 errores bajo carga ({detail})")
finish("drill 07")
