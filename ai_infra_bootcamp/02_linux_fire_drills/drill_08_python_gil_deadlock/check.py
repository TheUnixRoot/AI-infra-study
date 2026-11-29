"""Check del drill 08 (se ejecuta en el host con ./drill.sh check 08)."""
import concurrent.futures as cf
import re
import time

from drillkit import expect, finish, http, require_running, sh, wait_until

C, BASE = "drill08-app", "http://127.0.0.1:18108"
require_running(C)
expect(wait_until(lambda: http(BASE + "/health", timeout=3)[0] == 200, 15), "/health responde", "/health no responde")

src = sh(C, "cat /opt/app/app.py")
m = re.search(r"ThreadPoolExecutor\(\s*max_workers\s*=\s*(\d+)", src)
expect(m is None or int(m.group(1)) <= 4, "el tamaño del pool de E/S no se ha subido",
       "has subido max_workers del pool: eso solo mueve el umbral del pico que lo dispara")

paths = [p for i in range(20) for p in (f"/api/profile?uid={i}", "/api/transfer", "/api/audit")]
for round_ in (1, 2):
    t0 = time.time()
    with cf.ThreadPoolExecutor(60) as ex:
        res = list(ex.map(lambda p: http(BASE + p, timeout=10), paths))
    ok = sum(r[0] == 200 for r in res)
    hung = sum(r[0] == 0 for r in res)
    expect(ok == 60, f"pico {round_}: 60/60 respuestas en {time.time() - t0:.1f} s",
           f"pico {round_}: solo {ok}/60 respuestas ({hung} colgadas sin respuesta tras 10 s)")
    if ok != 60:
        break
finish("drill 08")
