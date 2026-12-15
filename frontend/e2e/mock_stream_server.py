"""Tiny stand-in for the MusiFind API that streams a fake job's score as it is made.

Serves the built app (frontend/dist) and the API endpoints the UI uses. A job emits a
`partial` SSE event about every second (MOCK_SEG_S), each with one more segment of 4
measures transcribed, out of order, preferring the segment the browser says it is viewing
(POST .../focus). Measures are built from e2e/fixtures/*.musicxml; pending measures are
hidden-rest measures with a "Not transcribed yet" direction, as in STREAMING.md.

Usage: python e2e/mock_stream_server.py [PORT]   (default 8765)
"""
import json
import os
import re
import sys
import threading
import time
import uuid
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIST = HERE.parent / "dist"
FIX = HERE / "fixtures"
SEG_S = float(os.environ.get("MOCK_SEG_S", "1.0"))
TOTAL = int(os.environ.get("MOCK_MEASURES", "32"))
SEG_BARS = 4
BAR_S = 2.4
FOCUS_LOG = []

UPLOAD = {
    "filename": "demo-song.wav", "status": "ready",
    "metadata": {"format": "wav", "codec": "pcm_s16le", "duration_s": TOTAL * BAR_S, "sample_rate": 44100, "channels": 2, "bit_rate": None},
    "signal": {"peak_dbfs": -1.0, "rms_dbfs": -14.0, "clipped_fraction": 0.0, "silent_fraction": 0.0, "warnings": []},
    "presence": {i: {"probability": 0.9, "confidence": "high", "method": "mock"} for i in ("guitar", "piano", "drums")},
    "presence_error": None, "presence_refined": True, "expires_at": time.time() + 3600,
}


def build_xml(fixture: str, ready: set) -> str:
    src = (FIX / fixture).read_text()
    m = re.search(r"(<measure number=\"1\">)(.*?)(</measure>)", src, re.S)
    body = m.group(2)
    attrs = re.search(r"<attributes>.*?</attributes>", body, re.S).group(0)
    notes_only = re.sub(r"<attributes>.*?</attributes>", "", body, flags=re.S)
    notes_only = re.sub(r"<direction[^>]*>\s*<direction-type>\s*<metronome>.*?</direction>", "", notes_only, flags=re.S)
    tempo = re.search(r"<direction[^>]*>\s*<direction-type>\s*<metronome>.*?</direction>", body, re.S)
    div = int(re.search(r"<divisions>(\d+)</divisions>", attrs).group(1))
    beats = int(re.search(r"<beats>(\d+)</beats>", attrs).group(1))
    staves = int((re.search(r"<staves>(\d+)</staves>", attrs) or [None, "1"])[1])
    dur = div * beats
    rests = "<backup><duration>%d</duration></backup>" % dur
    rest = lambda s: (f'<note print-object="no"><rest measure="yes"/><duration>{dur}</duration><voice>{1 if s == 1 else 5}</voice>'
                      + (f"<staff>{s}</staff>" if staves > 1 else "") + "</note>")
    pending = ('<direction placement="above"><direction-type><words>Not transcribed yet</words></direction-type></direction>'
               + rests.join(rest(s) for s in range(1, staves + 1)))
    out = []
    for n in range(1, TOTAL + 1):
        head = attrs + (tempo.group(0) if tempo else "") if n == 1 else ""
        out.append(f'<measure number="{n}">{head}{notes_only if n in ready else pending}</measure>')
    return src[: m.start()] + "\n".join(out) + src[m.end():]


class Job:
    def __init__(self, upload_id, instrument, cached=False):
        self.id = uuid.uuid4().hex[:12]
        self.upload_id = upload_id
        self.instrument = instrument
        self.cached = cached
        self.state = "queued"
        self.stage_text = "Waiting"
        self.detail = None
        self.ready = set()
        self.revision = -1
        self.partial = None
        self.focus = None
        self.cv = threading.Condition()
        threading.Thread(target=self.run, daemon=True).start()

    def fixtures(self):
        return {"guitar": ("guitar_score.musicxml", "guitar_tab.musicxml"), "piano": ("piano.musicxml", None), "drums": ("drums.musicxml", None)}[self.instrument]

    def make_partial(self):
        score, tab = self.fixtures()
        self.revision += 1
        segs = len(self.ready) // SEG_BARS
        self.partial = {
            "musicxml": build_xml(score, self.ready), "musicxml_tab": build_xml(tab, self.ready) if tab else None,
            "measures": {"total": TOTAL, "ready": sorted(self.ready)}, "covered_s": segs * SEG_BARS * BAR_S,
            "duration_s": TOTAL * BAR_S, "bar_times": [i * BAR_S for i in range(TOTAL + 1)], "revision": self.revision,
        }

    def set(self, **kw):
        with self.cv:
            for k, v in kw.items():
                setattr(self, k, v)
            self.cv.notify_all()

    def run(self):
        if self.cached:
            self.set(state="completed", stage_text="Done")
            return
        time.sleep(0.3)
        self.set(state="separating", stage_text="Separating instrument", detail="Finding the beat and bar lines")
        time.sleep(0.5)
        with self.cv:
            self.make_partial()
            self.state, self.stage_text, self.detail = "transcribing", "Transcribing musical information", "Transcribing measures in the order you view them"
            self.cv.notify_all()
        n = max(1, TOTAL // SEG_BARS)
        todo = sorted(range(n), key=lambda s: (s * 7) % n)  # out of order, segment 0 first
        while todo:
            time.sleep(SEG_S)
            seg = todo[0]
            if self.focus and self.focus > 1:  # at the very start keep the mock's out-of-order plan
                want = (self.focus - 1) // SEG_BARS
                seg = min(todo, key=lambda s: abs(s - want))
            todo.remove(seg)
            with self.cv:
                self.ready |= set(range(seg * SEG_BARS + 1, seg * SEG_BARS + SEG_BARS + 1))
                self.make_partial()
                self.cv.notify_all()
        time.sleep(0.3)
        self.set(state="completed", stage_text="Done", detail=None)

    def public(self):
        return {"id": self.id, "upload_id": self.upload_id, "instrument": self.instrument, "mode": "standard", "quality": "standard",
                "state": self.state, "stage_text": self.stage_text, "stage_progress": None, "detail": self.detail, "error": None,
                "cached": self.cached, "preview_until_s": None}

    def result(self):
        score, tab = self.fixtures()
        allm = set(range(1, TOTAL + 1))
        return {"instrument": self.instrument, "mode": "standard", "quality": "standard", "is_simulated": False,
                "isolation": {"status": "ok", "model": "mock", "confidence": 0.9, "reliable": True, "warnings": [], "metrics": {}},
                "transcription": {"instrument": self.instrument, "tempo_bpm": 100, "time_signature": "4/4", "notes": [], "warnings": []},
                "musicxml": build_xml(score, allm), "musicxml_tab": build_xml(tab, allm) if tab else None,
                "stem_preview": False, "timings": {}}


JOBS = {}
SEEN = set()  # (upload, instrument) pairs already done: a repeat is a cache hit


class H(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript", ".mjs": "text/javascript",
                      ".woff2": "font/woff2", ".wasm": "application/wasm"}

    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(DIST), **kw)

    def log_message(self, fmt, *args):
        if "/api/" in (args[0] if args else ""):
            sys.stderr.write("%s\n" % (fmt % args))

    def send_json(self, obj, code=200):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    def sse(self, gen):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        try:
            for msg in gen:
                self.wfile.write(b"data: " + json.dumps(msg).encode() + b"\n\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        self.close_connection = True

    def job_events(self, job):
        sent_state, sent_rev = None, -1
        while True:
            with job.cv:
                job.cv.wait_for(lambda: (job.state, job.stage_text, job.detail) != sent_state or job.revision != sent_rev, timeout=15)
                st, rev, partial = (job.state, job.stage_text, job.detail), job.revision, job.partial
                pub = job.public()
            if rev != sent_rev and partial:
                sent_rev = rev
                yield {"type": "partial", "partial": partial}
            if st != sent_state:
                sent_state = st
                yield {"type": "job", "job": pub}
                if job.state in ("completed", "failed"):
                    return

    def route(self, method):
        path = self.path.split("?")[0]
        if not path.startswith("/api/"):
            if method != "GET":
                return self.send_json({"detail": "no"}, 405)
            if not (DIST / path.lstrip("/")).is_file():
                self.path = "/index.html"
            return super().do_GET()
        p = path.strip("/").split("/")[1:]
        if p == ["config"]:
            return self.send_json({"max_upload_mb": 40})
        if p == ["uploads"] and method == "POST":
            self.body()
            uid = uuid.uuid4().hex[:12]
            return self.send_json({"upload": {"id": uid, **UPLOAD}, "token": "mock-token"}, 201)
        if len(p) >= 2 and self.headers.get("X-MusiFind-Token") != "mock-token":
            return self.send_json({"detail": {"code": "forbidden", "message": "Missing token"}}, 403)
        uid = p[1] if len(p) > 1 else None
        if len(p) == 2:
            if method == "DELETE":
                self.send_response(204)
                self.end_headers()
                return
            return self.send_json({"upload": {"id": uid, **UPLOAD}})
        if p[2:] == ["events"]:
            return self.sse(iter([{"type": "upload", "upload": {"id": uid, **UPLOAD}}]))
        if p[2:] == ["jobs"] and method == "POST":
            inst = json.loads(self.body() or b"{}").get("instrument", "guitar")
            job = Job(uid, inst, cached=(uid, inst) in SEEN)
            SEEN.add((uid, inst))
            JOBS[job.id] = job
            return self.send_json({"job": job.public()}, 201)
        if len(p) >= 4 and p[2] == "jobs":
            job = JOBS.get(p[3])
            if not job:
                return self.send_json({"detail": {"code": "not_found", "message": "No such job"}}, 404)
            rest = p[4:]
            if rest == []:
                return self.send_json({"job": job.public()})
            if rest == ["events"]:
                return self.sse(self.job_events(job))
            if rest == ["partial"]:
                return self.send_json({"partial": job.partial}) if job.partial else self.send_json({"detail": {"code": "not_found", "message": "none"}}, 404)
            if rest == ["focus"] and method == "POST":
                m = int(json.loads(self.body() or b"{}").get("measure", 1))
                job.focus = m
                FOCUS_LOG.append(m)
                sys.stderr.write(f"FOCUS measure={m}\n")
                self.send_response(204)
                self.end_headers()
                return
            if rest == ["result"]:
                return self.send_json({"result": job.result()})
            if rest == ["preview"] or rest == ["stem"]:
                return self.send_json({"detail": {"code": "not_found", "message": "none"}}, 404)
        return self.send_json({"detail": {"code": "not_found", "message": path}}, 404)

    def do_GET(self):
        self.route("GET")

    def do_POST(self):
        self.route("POST")

    def do_DELETE(self):
        self.route("DELETE")


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    srv = ThreadingHTTPServer(("127.0.0.1", port), H)
    srv.daemon_threads = True
    print(f"mock MusiFind API on http://127.0.0.1:{port}", flush=True)
    srv.serve_forever()
