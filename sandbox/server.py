"""A small local web server: the page, and a JSON interface to the searches."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from signal_seeker.spec import ACTION_NAMES, ACTIONS

from .jobs import Jobs
from .simulate import LEVELS, LIMITS, STRATEGIES, Setup, reach

STATIC = Path(__file__).parent / "static"
FILES = {"/": ("index.html", "text/html"), "/style.css": ("style.css", "text/css"), "/app.js": ("app.js", "text/javascript")}
NAMES = {s[0] for s in STRATEGIES}
MAX_BODY = 10_000


def options() -> dict:
    return dict(levels=LEVELS, limits=LIMITS, actions=ACTIONS.tolist(), action_names=ACTION_NAMES,
                strategies=[dict(zip(("name", "label", "about", "group"), s)) for s in STRATEGIES])


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "SignalSeeker"

    def log_message(self, *args):
        pass

    def send(self, code: int, body, kind="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'")
        if code >= 400:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        self.wfile.write(data)

    def handle_one(self, method: str):
        port = self.server.server_address[1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        # Only pages served from here may talk to this server, whatever else the browser has open.
        if self.headers.get("Host") not in hosts or origin and origin not in {f"http://{h}" for h in hosts}:
            return self.send(403, dict(error="Open the sandbox from its own address."))
        path, jobs = urlsplit(self.path).path, self.server.jobs
        try:
            if method == "GET" and path in FILES:
                name, kind = FILES[path]
                return self.send(200, (STATIC / name).read_bytes(), kind)
            if method == "GET" and path == "/api/options":
                return self.send(200, options())
            if method == "POST" and path in ("/api/races", "/api/reach"):
                length = self.headers.get("Content-Length", "")
                if not length.isdigit() or int(length) > MAX_BODY or self.headers.get_content_type() != "application/json":
                    return self.send(400, dict(error="That request was not understood."))
                data = json.loads(self.rfile.read(int(length)))
                setup = Setup.parse(data.get("setup") if isinstance(data, dict) else None)
                if path == "/api/reach":
                    return self.send(200, dict(reach=reach(setup.strength, setup.sigma)))
                planners = data.get("planners")
                if not isinstance(planners, list) or len(planners) != 2 or not all(isinstance(p, str) and p in NAMES for p in planners):
                    raise ValueError("Choose two strategies from the list.")
                name = jobs.race(setup, planners)
                return self.send(201, dict(id=name, limit=setup.scenario.reading_budget))
            part = path.split("/")  # /api/races/ID or /api/races/ID/result
            if part[:3] == ["", "api", "races"] and len(part) in (4, 5):
                if method == "GET" and len(part) == 4:
                    return self.send(200, jobs.status(part[3]))
                if method == "GET" and part[4] == "result":
                    data = jobs.result(part[3])
                    return self.send(200, data) if data else self.send(409, dict(error="That run has not finished."))
                if method == "DELETE" and len(part) == 4:
                    jobs.stop(part[3])
                    return self.send(200, {})
            return self.send(404, dict(error="Not found."))
        except KeyError:
            return self.send(404, dict(error="That run is no longer available."))
        except ValueError as e:  # includes malformed JSON
            return self.send(400, dict(error="That request was not understood." if isinstance(e, json.JSONDecodeError) else str(e)))
        except RuntimeError as e:
            return self.send(503, dict(error=str(e)))

    def do_GET(self): self.handle_one("GET")
    def do_POST(self): self.handle_one("POST")
    def do_DELETE(self): self.handle_one("DELETE")


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False  # on Windows, reuse would let two sandboxes share a port

    def __init__(self, port: int, jobs: Jobs | None = None):
        super().__init__(("127.0.0.1", port), Handler)
        self.jobs = jobs or Jobs()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/"

    def handle_error(self, request, client_address):
        pass  # a closed browser tab is not an error
