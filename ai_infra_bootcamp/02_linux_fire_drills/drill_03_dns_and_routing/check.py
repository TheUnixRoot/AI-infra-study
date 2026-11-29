"""Check del drill 03 (se ejecuta en el host con ./drill.sh check 03)."""
import hashlib

from drillkit import docker, expect, finish, http, require_running, sh, wait_until

APP, BACK, URL = "drill03-app", "drill03-backend", "http://127.0.0.1:18103/health"
require_running(APP, BACK)

backend_src = sh(BACK, "cat /opt/backend/backend.py")
expect(hashlib.sha256(backend_src.encode()).hexdigest()[:12] == "639b372d2597", "el backend no se ha modificado",
       "el backend se ha modificado: la avería no está ahí")


def healthy_round():
    res = [http(URL, timeout=4) for _ in range(10)]
    return res, all(code == 200 and secs < 1.0 and '"inventory"' in body for code, body, secs in res)


wait_until(lambda: http(URL, timeout=4)[0] != 0, 10)
res, ok = healthy_round()
worst = max(res, key=lambda r: r[2])
expect(ok, "/health responde 200 en < 1 s con datos del backend (10/10)",
       f"/health no está sano: {sum(r[0] == 200 for r in res)}/10 respuestas 200, la más lenta tardó {worst[2]:.1f} s (HTTP {worst[0]})")

if ok:
    print("  … reiniciando el contenedor de storefront")
    docker("restart", "-t", "1", APP, timeout=60)
    wait_until(lambda: http(URL, timeout=4)[0] != 0, 20)
    res, ok2 = healthy_round()
    expect(ok2, "el arreglo sobrevive al reinicio", "tras reiniciar el contenedor, el fallo vuelve")
finish("drill 03")
