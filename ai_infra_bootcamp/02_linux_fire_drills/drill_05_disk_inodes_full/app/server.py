"""uploads: guarda ficheros subidos y mantiene sesiones efímeras en disco (con limpieza periódica por TTL)."""
import json
import os
import threading
import time
import uuid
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


def cleaner():
    """Borra sesiones caducadas cada CLEANUP_EVERY_S segundos."""
    ttl, every, d = float(CFG["SESSION_TTL_S"]), float(CFG["CLEANUP_EVERY_S"]), CFG["CLEANUP_DIR"]
    while True:
        try:
            now = time.time()
            for name in os.listdir(d):
                p = os.path.join(d, name)
                try:
                    if now - os.stat(p).st_mtime > ttl:
                        os.remove(p)
                except FileNotFoundError:
                    pass
        except FileNotFoundError:
            pass  # todavía no hay sesiones
        time.sleep(every)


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
        if self.path == "/session":
            sid = uuid.uuid4().hex
            try:
                with open(os.path.join(CFG["SESSION_DIR"], f"{sid}.sess"), "w") as f:
                    f.write(json.dumps({"sid": sid, "ts": time.time()}))
            except OSError as e:
                return self.reply(507, {"error": e.strerror})
            return self.reply(200, {"sid": sid})
        self.reply(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/upload":
            return self.reply(404, {"error": "not found"})
        data = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        name = f"{uuid.uuid4().hex}.bin"
        try:
            with open(os.path.join(CFG["UPLOAD_DIR"], name), "wb") as f:
                f.write(data)
        except OSError as e:
            return self.reply(507, {"error": e.strerror})
        self.reply(201, {"stored": name, "bytes": len(data)})

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    for d in (CFG["UPLOAD_DIR"], CFG["SESSION_DIR"]):
        os.makedirs(d, exist_ok=True)
    threading.Thread(target=cleaner, daemon=True).start()
    print(f"uploads en :8080 (pid {os.getpid()})", flush=True)
    ThreadingHTTPServer(("0.0.0.0", 8080), Handler).serve_forever()
