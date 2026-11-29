"""Tráfico normal: ~20 sesiones nuevas por segundo contra el servicio (no forma parte de la avería)."""
import time
import urllib.request

time.sleep(2)
while True:
    try:
        urllib.request.urlopen("http://127.0.0.1:8080/session", timeout=2).read()
    except Exception:  # noqa: BLE001 - el servicio puede estar reiniciándose
        time.sleep(0.5)
    time.sleep(0.05)
