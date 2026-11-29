"""enricher: consume jobs de /var/spool/jobs, los enriquece y publica estadísticas en :8080/stats."""
import json
import os
from collections import OrderedDict
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SPOOL = "/var/spool/jobs"
FEATURES_KB = 512  # tamaño del vector de features que calcula cada job

# Evita reprocesar jobs duplicados que a veces reenvía el productor.
# ARREGLO: solo se recuerdan los IDs (no el resultado de 512 KB) y con tamaño acotado (LRU).
DEDUP_MAX = 50_000
_processed_jobs = OrderedDict()

stats = {"processed": 0, "duplicates": 0, "pid": os.getpid(), "started_at": time.time()}


def enrich(job):
    features = bytearray(b"\x5a") * (FEATURES_KB * 1024)  # simula el cálculo de features/embeddings
    return {"id": job["id"], "features": features, "ts": time.time()}


def process(path):
    with open(path) as f:
        job = json.load(f)
    os.remove(path)
    if job["id"] in _processed_jobs:
        stats["duplicates"] += 1
        return
    result = enrich(job)  # en producción: se publica/persiste y se suelta, no se guarda en memoria
    _processed_jobs[job["id"]] = result["ts"]
    if len(_processed_jobs) > DEDUP_MAX:
        _processed_jobs.popitem(last=False)
    stats["processed"] += 1


def loop():
    os.makedirs(SPOOL, exist_ok=True)
    while True:
        names = sorted(n for n in os.listdir(SPOOL) if n.endswith(".json"))
        for n in names:
            try:
                process(os.path.join(SPOOL, n))
            except (OSError, ValueError) as e:
                print(f"error procesando {n}: {e}", flush=True)
        if not names:
            time.sleep(0.05)


class Stats(BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({**stats, "uptime_s": round(time.time() - stats["started_at"], 1)}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print(f"enricher arrancado (pid {os.getpid()})", flush=True)
    threading.Thread(target=ThreadingHTTPServer(("0.0.0.0", 8080), Stats).serve_forever, daemon=True).start()
    loop()
