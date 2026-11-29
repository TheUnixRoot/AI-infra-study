"""Check del drill 01 (se ejecuta en el host con ./drill.sh check 01)."""
import json
import time

from drillkit import expect, finish, http, require_running, sh, wait_until

C, URL = "drill01-app", "http://127.0.0.1:18101/stats"
require_running(C)

mem_max = sh(C, "cat /sys/fs/cgroup/memory.max")
expect(mem_max.isdigit() and int(mem_max) <= 96 * 1024 * 1024,
       "el límite de memoria del contenedor sigue en 96 MiB",
       f"el límite de memoria ha cambiado ({mem_max}): arregla la causa, no el síntoma")


def stats():
    code, body, _ = http(URL, timeout=3)
    return json.loads(body) if code == 200 else None


if not expect(wait_until(lambda: stats() is not None, 15), "el worker responde en /stats", "el worker no responde en /stats"):
    finish("drill 01")
before = stats()
events = lambda: dict(line.split() for line in sh(C, "cat /sys/fs/cgroup/memory.events").splitlines() if line)  # noqa: E731
kills0 = int(events().get("oom_kill", 0))

print("  … encolando una ráfaga de 400 jobs")
sh(C, "python -c \"import json,os,uuid\n"
      "for i in range(400):\n"
      "    j=uuid.uuid4().hex; p='/var/spool/jobs/burst-%04d-%s' % (i, j)\n"
      "    open(p+'.tmp','w').write(json.dumps({'id': j, 'source': 'check'})); os.rename(p+'.tmp', p+'.json')\"")

pids, done = set(), [False]


def progressed():
    s = stats()
    if s:
        pids.add(s["pid"])
        done[0] = s["pid"] == before["pid"] and s["processed"] - before["processed"] >= 400
    return done[0] or len(pids) > 1


wait_until(progressed, 60, every=0.3)
time.sleep(1)
progressed()
expect(pids == {before["pid"]}, "el worker no se ha reiniciado durante la ráfaga",
       "el worker se reinició durante la ráfaga (el PID y el contador cambiaron)")
expect(done[0], "los 400 jobs de la ráfaga se han procesado", "no se procesaron los 400 jobs de la ráfaga")
expect(int(events().get("oom_kill", 0)) == kills0, "ningún proceso ha muerto de forma inesperada",
       "algún proceso del contenedor ha muerto de forma inesperada durante la ráfaga")
finish("drill 01")
