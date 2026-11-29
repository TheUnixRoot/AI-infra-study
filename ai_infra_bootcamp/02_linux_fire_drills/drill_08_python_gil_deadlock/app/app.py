"""accounts-api: perfiles (con llamadas a servicios externos en un pool de E/S) y movimientos contables."""
import faulthandler
import json
import os
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

IO_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="io")  # límite de conexiones a los servicios externos

ledger_lock = threading.Lock()  # protege el libro de cuentas
audit_lock = threading.Lock()   # protege el registro de auditoría
ledger = {"balance": 1_000_000}
audit_log = []


# ---------------------------------------------------------------- perfiles
def fetch_avatar(uid):
    time.sleep(0.05)  # llamada al CDN
    return f"https://cdn.example/avatars/{uid}.png"


def fetch_profile(uid):
    time.sleep(0.05)  # llamada al servicio de usuarios
    avatar = IO_POOL.submit(fetch_avatar, uid).result()
    return {"uid": uid, "name": f"user-{uid}", "avatar": avatar}


# ---------------------------------------------------------------- contabilidad
def transfer(amount):
    with ledger_lock:
        ledger["balance"] -= amount
        time.sleep(0.01)
        with audit_lock:
            audit_log.append({"op": "transfer", "amount": amount, "ts": time.time()})
    return {"balance": ledger["balance"]}


def audit_snapshot():
    with audit_lock:
        entries = len(audit_log)
        time.sleep(0.01)
        with ledger_lock:
            balance = ledger["balance"]
    return {"entries": entries, "balance": balance}


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/health":
            return self.reply(200, {"ok": True})
        if url.path == "/api/profile":
            uid = int(parse_qs(url.query).get("uid", ["0"])[0])
            return self.reply(200, IO_POOL.submit(fetch_profile, uid).result())
        if url.path == "/api/transfer":
            return self.reply(200, transfer(1))
        if url.path == "/api/audit":
            return self.reply(200, audit_snapshot())
        self.reply(404, {"error": "not found"})

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    os.makedirs("/var/log/drill", exist_ok=True)
    faulthandler.register(signal.SIGUSR1, file=open("/var/log/drill/stacks.log", "a"), all_threads=True)
    print(f"accounts-api en :8080 (pid {os.getpid()}); kill -USR1 {os.getpid()} vuelca las pilas", flush=True)
    ThreadingHTTPServer(("0.0.0.0", 8080), Handler).serve_forever()
