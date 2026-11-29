"""catalog-api: sirve fichas de producto desde disco y deja un registro de auditoría de cada lectura."""
import json
import os
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ITEMS = "/var/lib/catalog/items"
AUDIT_LOG = "/var/log/drill/audit.log"

# Auditoría "por lotes": los ficheros se abren al registrar y se vuelcan/cierran en flush_audit().
_pending_audit = []


def audit(event):
    f = open(AUDIT_LOG, "a", buffering=1)
    f.write(json.dumps(event) + "\n")
    _pending_audit.append(f)


def flush_audit():
    while _pending_audit:
        _pending_audit.pop().close()


def seed():
    os.makedirs(ITEMS, exist_ok=True)
    for i in range(100):
        with open(os.path.join(ITEMS, f"{i}.json"), "w") as f:
            json.dump({"id": i, "name": f"producto-{i}", "price_eur": round(9.99 + i, 2)}, f)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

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
        if not self.path.startswith("/api/item/"):
            return self.reply(404, {"error": "not found"})
        item_id = self.path.rsplit("/", 1)[-1]
        try:
            with open(os.path.join(ITEMS, f"{int(item_id)}.json")) as f:
                item = json.load(f)
            audit({"ts": time.time(), "item": item_id, "client": self.client_address[0]})
            self.reply(200, item)
        except (ValueError, FileNotFoundError):
            self.reply(404, {"error": "no such item"})
        except OSError as e:
            self.reply(500, {"error": str(e)})

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    seed()
    print(f"catalog-api escuchando en :8080 (pid {os.getpid()})", flush=True)
    ThreadingHTTPServer(("0.0.0.0", 8080), Handler).serve_forever()
