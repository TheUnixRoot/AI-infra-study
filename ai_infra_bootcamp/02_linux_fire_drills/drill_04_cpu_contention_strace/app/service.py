"""reports: genera informes; solo puede haber un informe en curso a la vez (exclusión mutua entre procesos)."""
import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOCK = "/var/lib/reports/report.lock"


def acquire_lock():
    # Espera a que termine el informe en curso (puede haber otra instancia del servicio en el nodo).
    while os.path.exists(LOCK):
        pass
    with open(LOCK, "w") as f:
        f.write(str(os.getpid()))


def release_lock():
    os.remove(LOCK)


def build_report():
    acquire_lock()
    try:
        total = sum(i * i for i in range(200_000))
        time.sleep(0.05)
        return {"rows": 200_000, "checksum": total % 1_000_003, "generated_at": time.time()}
    finally:
        release_lock()


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            return self.reply(200, {"ok": True})
        if self.path == "/report":
            return self.reply(200, build_report())
        self.reply(404, {"error": "not found"})

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    os.makedirs(os.path.dirname(LOCK), exist_ok=True)
    print(f"reports en :8080 (pid {os.getpid()})", flush=True)
    ThreadingHTTPServer(("0.0.0.0", 8080), Handler).serve_forever()
