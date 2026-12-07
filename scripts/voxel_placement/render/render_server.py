"""Serves the tournament render engine (#186): the viewer page and a Server-Sent-Events stream of the trainer's step log.

    ./venv_tournament/bin/python scripts/voxel_placement/render/render_server.py --log <steps.ndjson> --port 8766

GET /            the viewer (viewer.html)
GET /events      the step log as SSE. Each message is one log line; its id is the byte offset after that line, so a reconnecting browser
                 resumes exactly where it was (Last-Event-ID), and ?from=<offset> replays from any point (0 = the whole run).

The server only reads the log. A line the trainer is still writing is held back until its newline arrives, so the browser never sees half an event.
"""
from __future__ import annotations

import argparse
import http.server
import socketserver
import time
from pathlib import Path
from urllib.parse import parse_qs, urlparse

VIEWER = Path(__file__).with_name("viewer.html")
POLL, PING = 0.05, 15.0
CHUNK = 1 << 20


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    log_path = None

    def log_message(self, *args):
        pass

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/":
            body = VIEWER.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        elif url.path == "/events":
            self.events(parse_qs(url.query))
        else:
            self.send_error(404)

    def events(self, q):
        off = int((q.get("from") or [self.headers.get("Last-Event-ID") or 0])[0])
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        last_sent, f = time.time(), None
        try:
            while True:
                if f is None and self.log_path.exists():
                    f = open(self.log_path, "rb")
                if f is not None:
                    if self.log_path.stat().st_size < off:                     # the log was replaced: start over
                        off = 0
                        self.wfile.write(b"event: reset\ndata: {}\n\n")
                    f.seek(off)
                    buf = f.read(CHUNK)
                    end = buf.rfind(b"\n") + 1                               # only whole lines
                    if end:
                        out, pos = [], off
                        for line in buf[:end].split(b"\n")[:-1]:
                            pos += len(line) + 1
                            out.append(b"id: %d\ndata: %s\n\n" % (pos, line))
                        self.wfile.write(b"".join(out))
                        self.wfile.flush()
                        off, last_sent = pos, time.time()
                        continue
                if time.time() - last_sent > PING:
                    self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
                    last_sent = time.time()
                time.sleep(POLL)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            if f is not None:
                f.close()


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_server(log, host, port):
    handler = type("H", (Handler,), dict(log_path=Path(log)))
    return Server((host, port), handler)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True, help="the trainer's --steplog file")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--host", default="0.0.0.0")
    a = ap.parse_args()
    srv = make_server(a.log, a.host, a.port)
    print(f"render engine on http://{a.host}:{a.port}/  (log {a.log})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
