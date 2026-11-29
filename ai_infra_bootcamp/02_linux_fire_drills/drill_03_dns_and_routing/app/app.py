"""storefront: su /health depende de que el backend `inventory` responda."""
import json
import os
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def load_env(path="/opt/app/app.env"):
    env = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    return env


CFG = load_env()
BACKEND = f"http://{CFG['BACKEND_HOST']}:{CFG['BACKEND_PORT']}/health"


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/health":
            return self.reply(404, {"error": "not found"})
        try:
            with urllib.request.urlopen(BACKEND, timeout=float(CFG.get("BACKEND_TIMEOUT_S", 3))) as r:
                backend = json.loads(r.read())
        except Exception as e:  # noqa: BLE001
            print(f"health: fallo llamando a {BACKEND}: {type(e).__name__}: {e}", flush=True)
            return self.reply(502, {"error": "backend unreachable"})
        self.reply(200, {"storefront": "ok", "backend": backend})

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print(f"storefront en :8080 (pid {os.getpid()}), backend={BACKEND}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", 8080), Handler).serve_forever()
