"""probe-agent: lanza una sonda externa cada 0,5 s y expone /health."""
import json
import os
import signal
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

probes = {"launched": 0, "errors": 0}


# ARREGLO 1 (zombis): esperar a la sonda. subprocess.run hace waitpid(); con os.spawnlp(P_NOWAIT) nadie recogía
# el estado de salida y cada sonda quedaba <defunct> ocupando una entrada en la tabla de procesos (pids_limit).
def run_probe():
    subprocess.run(["sh", "-c", "exit 0"], check=False, timeout=5)


def probe_loop(stop):
    while not stop.is_set():
        try:
            run_probe()
            probes["launched"] += 1
        except (OSError, subprocess.SubprocessError) as e:
            probes["errors"] += 1
            print(f"probe: no se pudo lanzar la sonda: {e}", flush=True)
        stop.wait(0.5)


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
    stop = threading.Event()
    server = ThreadingHTTPServer(("0.0.0.0", 8080), Handler)

    # ARREGLO 2 (parada de 10 s): como PID 1, el kernel no aplica la acción por defecto de SIGTERM (terminar);
    # sin manejador la señal se ignora y Docker acaba enviando SIGKILL tras el grace period. Se instala un manejador
    # que para el servidor ordenadamente. (Alternativa: `init: true` en compose, pero eso solo arregla las señales
    # y los huérfanos; los hijos directos sin esperar seguirían siendo zombis de este proceso.)
    def on_term(signum, frame):
        stop.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, on_term)
    threading.Thread(target=probe_loop, args=(stop,), daemon=True).start()
    server.serve_forever()
    print("probe-agent: parada limpia", flush=True)
