"""probe-agent: lanza una sonda externa cada 0,5 s y expone /health."""
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

probes = {"launched": 0, "errors": 0}


def run_probe():
    # La sonda es un script externo "legacy"; se lanza en segundo plano para no bloquear el bucle.
    os.spawnlp(os.P_NOWAIT, "sh", "sh", "-c", "exit 0")


def probe_loop():
    while True:
        try:
            run_probe()
            probes["launched"] += 1
        except OSError as e:
            probes["errors"] += 1
            print(f"probe: no se pudo lanzar la sonda: {e}", flush=True)
        time.sleep(0.5)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({"ok": True, **probes}).encode()
        self.send_response(200 if self.path == "/health" else 404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print(f"probe-agent arrancado (pid {os.getpid()})", flush=True)
    threading.Thread(target=probe_loop, daemon=True).start()
    ThreadingHTTPServer(("0.0.0.0", 8080), Handler).serve_forever()
