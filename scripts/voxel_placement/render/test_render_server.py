import http.client
import tempfile
import threading
import time
import unittest
from pathlib import Path

from scripts.voxel_placement.render import render_server as R


def read_events(resp, n, timeout=5.0):
    """Read n SSE data events (id, data) from an open response."""
    out, cur, t0 = [], {}, time.time()
    while len(out) < n and time.time() - t0 < timeout:
        line = resp.fp.readline().decode().rstrip("\n")
        if line.startswith(":"):
            continue
        if line == "":
            if "data" in cur:
                out.append((cur.get("id"), cur["data"]))
            cur = {}
            continue
        key, _, val = line.partition(": ")
        cur[key] = val
    return out


class Server(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.log = Path(self.dir.name) / "steps.ndjson"
        self.log.write_text('{"n":1}\n{"n":2}\n')
        self.srv = R.make_server(self.log, "127.0.0.1", 0)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()
        self.dir.cleanup()

    def get(self, path, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        c.request("GET", path, headers=headers or {})
        return c, c.getresponse()

    def test_backlog_then_live_append(self):
        c, r = self.get("/events")
        self.assertEqual(r.getheader("Content-Type"), "text/event-stream")
        self.assertEqual([d for _, d in read_events(r, 2)], ['{"n":1}', '{"n":2}'])
        with open(self.log, "a") as f:
            f.write('{"n":3}\n')
        self.assertEqual([d for _, d in read_events(r, 1)], ['{"n":3}'])
        c.close()

    def test_resume_from_last_event_id(self):
        c, r = self.get("/events")
        first = read_events(r, 1)[0]
        c.close()
        c2, r2 = self.get("/events", {"Last-Event-ID": first[0]})
        self.assertEqual([d for _, d in read_events(r2, 1)], ['{"n":2}'])
        c2.close()

    def test_from_query_replays_from_offset(self):
        c, r = self.get("/events?from=0")
        self.assertEqual(len(read_events(r, 2)), 2)
        c.close()

    def test_partial_line_is_held_back_until_complete(self):
        with open(self.log, "a") as f:
            f.write('{"n":3')                                   # the writer is mid-line
        c, r = self.get("/events")
        self.assertEqual(len(read_events(r, 2)), 2)
        with open(self.log, "a") as f:
            f.write('}\n')
        self.assertEqual([d for _, d in read_events(r, 1)], ['{"n":3}'])
        c.close()

    def test_viewer_is_served_without_caching(self):
        c, r = self.get("/")
        self.assertEqual(r.status, 200)
        self.assertIn("no-store", r.getheader("Cache-Control"))
        self.assertIn(b"<canvas", r.read())
        c.close()

    def test_unknown_path_is_404(self):
        c, r = self.get("/nope")
        self.assertEqual(r.status, 404)
        c.close()

    def test_missing_log_streams_once_it_appears(self):
        missing = Path(self.dir.name) / "later.ndjson"
        srv = R.make_server(missing, "127.0.0.1", 0)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=5)
        c.request("GET", "/events")
        r = c.getresponse()
        missing.write_text('{"n":9}\n')
        self.assertEqual([d for _, d in read_events(r, 1)], ['{"n":9}'])
        c.close()
        srv.shutdown()
        srv.server_close()


if __name__ == "__main__":
    unittest.main()
