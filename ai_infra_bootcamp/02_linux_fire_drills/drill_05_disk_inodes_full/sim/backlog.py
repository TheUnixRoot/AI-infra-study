"""Simulación del incidente: varios días de sesiones antiguas acumuladas en el volumen de uploads."""
import os
import time

SESS = "/var/spool/uploads/sessions"
os.makedirs(SESS, exist_ok=True)
os.makedirs("/var/spool/uploads/files", exist_ok=True)
old = time.time() - 3 * 86400
for i in range(1900):
    p = os.path.join(SESS, f"old-{i:05d}.sess")
    with open(p, "w") as f:
        f.write('{"user": %d}' % i)
    os.utime(p, (old, old))
