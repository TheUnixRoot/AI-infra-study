"""api: /api/fast responde al momento; /api/report hace un trabajo de ~1,5 s (lento por diseño, no es la avería)."""
import json
import os
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

REPORT_SECONDS = 1.5


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def reply(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        t0 = time.time()
        if self.path == "/api/fast":
            return self.reply(200, {"ok": True})
        if self.path == "/api/report":
            time.sleep(REPORT_SECONDS)
            return self.reply(200, {"ok": True, "duration_s": round(time.time() - t0, 2)})
        self.reply(404, {"error": "not found"})

    def log_message(self, *args):
        pass


class Server(HTTPServer):
    request_queue_size = 4  # backlog de listen()


if __name__ == "__main__":
    print(f"api en :8000 (pid {os.getpid()})", flush=True)
    Server(("0.0.0.0", 8000), Handler).serve_forever()
