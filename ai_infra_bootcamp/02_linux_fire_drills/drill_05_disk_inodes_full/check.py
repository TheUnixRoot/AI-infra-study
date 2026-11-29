"""Check del drill 05 (se ejecuta en el host con ./drill.sh check 05)."""
import time

from drillkit import expect, finish, http, require_running, sh, wait_until

C, BASE = "drill05-app", "http://127.0.0.1:18105"
require_running(C)
wait_until(lambda: http(BASE + "/health", timeout=3)[0] == 200, 15)

mount = next((l for l in sh(C, "cat /proc/mounts").splitlines() if " /var/spool/uploads " in l), "")
expect("size=65536k" in mount and "nr_inodes=2048" in mount, "el volumen no se ha ampliado ni reconfigurado",
       "la configuración del volumen /var/spool/uploads ha cambiado: arregla la causa, no el síntoma")


def uploads_ok(n=20):
    return sum(http(BASE + "/upload", "POST", b"x" * 1024, timeout=3)[0] == 201 for _ in range(n))


ok1 = uploads_ok()
expect(ok1 == 20, "las subidas funcionan (20/20)", f"las subidas fallan ({ok1}/20 correctas)")
print("  … 15 s de tráfico normal")
time.sleep(15)
ok2 = uploads_ok()
expect(ok2 == 20, "con tráfico normal las subidas siguen funcionando (20/20)",
       f"con el tráfico normal, las subidas vuelven a fallar al rato ({ok2}/20 correctas)")
finish("drill 05")
