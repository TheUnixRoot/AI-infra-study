"""reports: genera informes; solo puede haber un informe en curso a la vez (exclusión mutua entre procesos)."""
import fcntl
import json
import os
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOCK = "/var/lib/reports/report.lock"


# ARREGLO: cerrojo del kernel (flock) en vez de "existe el fichero".
#  - La espera bloquea el hilo en el kernel (0 % de CPU), no es un bucle activo.
#  - Si el proceso muere, el kernel libera el cerrojo: un fichero huérfano tras un reinicio ya no bloquea nada.
#  - flock es por descripción de fichero abierto: cada petición abre su propio fd, así que excluye también entre hilos.
@contextmanager
def report_lock():
    with open(LOCK, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.seek(0)
            f.truncate()
            f.write(str(os.getpid()))
            f.flush()
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def build_report():
    with report_lock():
        total = sum(i * i for i in range(200_000))
        time.sleep(0.05)
        return {"rows": 200_000, "checksum": total % 1_000_003, "generated_at": time.time()}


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
