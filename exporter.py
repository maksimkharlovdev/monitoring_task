"""Serve the latest completed experiment and switch between measured F1 values."""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from wsgiref.simple_server import make_server

from prometheus_client import CollectorRegistry, make_wsgi_app
from prometheus_client.core import GaugeMetricFamily

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
ACTIVE = REPORTS / ".active"
SAMPLES = ("reference", "current")


def select(sample):
    with NamedTemporaryFile(dir=REPORTS, mode="w", delete=False) as tmp:
        tmp.write(sample)
    Path(tmp.name).replace(ACTIVE)


def active_sample():
    return ACTIVE.read_text().strip() if ACTIVE.exists() else "current"


class Quality:
    def __init__(self, results):
        self.results = results

    def collect(self):
        sample = active_sample()
        yield GaugeMetricFamily("credit_f1", "F1 for bad risk in the active sample",
                                value=self.results[sample]["f1"])
        yield GaugeMetricFamily("credit_reference_f1", "F1 for bad risk in the reference sample",
                                value=self.results["reference"]["f1"])


def application():
    results = json.loads((REPORTS / "metrics.json").read_text())
    registry = CollectorRegistry()
    registry.register(Quality(results))
    metrics = make_wsgi_app(registry)
    pages = {
        "/": ("text/html", (ROOT / "dashboard.html").read_bytes()),
        "/evidently": ("text/html", (REPORTS / "evidently.html").read_bytes()),
    }

    def serve(environ, start_response):
        path = environ["PATH_INFO"]
        if path == "/metrics":
            return metrics(environ, start_response)
        if path == "/results":
            body = json.dumps({**results, "active": active_sample()}).encode()
            mime = "application/json"
        elif path in pages:
            mime, body = pages[path]
        else:
            start_response("404 Not Found", [("Content-Type", "text/plain")])
            return [b"Not found"]
        start_response("200 OK", [("Content-Type", mime + "; charset=utf-8"),
                                  ("Cache-Control", "no-store")])
        return [body]

    return serve


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--select", choices=SAMPLES, help="Change sample and exit")
    args = parser.parse_args()
    if args.select:
        select(args.select)
    else:
        with make_server("127.0.0.1", 8000, application()) as server:
            print("Dashboard and metrics at http://127.0.0.1:8000", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                print("Exporter stopped")
