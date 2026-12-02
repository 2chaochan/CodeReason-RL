"""Desktop Docker judge: authenticated loopback HTTP, never a public listener."""
import argparse
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading

from grpo.common import ROOT, DATA_VERSIONS, fingerprint, load_data, source_hashes
from grpo.backend import LocalJudge
from codereason.sandbox.client import InfrastructureError


class JudgeApplication:
    def __init__(self, backend=None):
        self.backend = backend or LocalJudge()
        self.tasks_by_version, datasets = {}, {}
        for version in DATA_VERSIONS:
            splits, datasets[version] = load_data(version)
            self.tasks_by_version[version] = {r["task_id"]: r for rows in splits.values() for r in rows}
        self.tasks = self.tasks_by_version["v1"]
        sys.path.insert(0, str(ROOT / "scripts"))
        from check_rlvr_judge import implementation_hashes
        self.health = {"runtime": self.backend.runtime, "data": datasets["v1"], "datasets": datasets,
                       "implementation_hashes": implementation_hashes(), "grpo_code": source_hashes()}
        self.lock = threading.Lock()

    def evaluate(self, payload):
        if not isinstance(payload, dict) or set(payload) not in ({"items"}, {"items", "data_version"}):
            raise ValueError("request schema")
        version = payload.get("data_version", "v1")
        if not isinstance(version, str) or version not in self.tasks_by_version:
            raise ValueError("unknown data version")
        tasks = self.tasks_by_version[version]
        items = payload["items"]
        if not isinstance(items, list) or not 0 < len(items) <= 128:
            raise ValueError("batch size")
        for item in items:
            if (not isinstance(item, dict) or set(item) != {"task_id", "completion"}
                    or not isinstance(item["task_id"], str) or item["task_id"] not in tasks
                    or not isinstance(item["completion"], str) or len(item["completion"].encode()) > 65536):
                raise ValueError("unknown task or invalid completion")
        with self.lock:
            results = self.backend.batch([(i["completion"], tasks[i["task_id"]]) for i in items])
        return {"request_sha256": fingerprint(items), "data_version": version, "results": results}


def handler_for(application, token):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass  # Do not log auth headers, candidate text or request payloads.

        def answer(self, status, value):
            body = json.dumps(value, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (OSError, BrokenPipeError):
                pass

        def authorized(self):
            if not hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + token):
                self.answer(401, {"error": "unauthorized"})
                return False
            return True

        def do_GET(self):
            if not self.authorized():
                return
            if self.path != "/health":
                self.answer(404, {"error": "unknown endpoint"})
                return
            self.answer(200, application.health)

        def do_POST(self):
            if not self.authorized():
                return
            if self.path != "/evaluate":
                self.answer(404, {"error": "unknown endpoint"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 2 * 1024**2:
                    raise ValueError("request size")
                self.connection.settimeout(30)
                raw = self.rfile.read(length)
                if len(raw) != length:
                    raise ValueError("incomplete request")
                result = application.evaluate(json.loads(raw))
            except InfrastructureError:
                self.answer(503, {"error": "judge infrastructure unavailable"})
            except (ValueError, KeyError, TypeError, OSError):
                self.answer(400, {"error": "invalid request"})
            else:
                self.answer(200, result)
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--token-file", required=True, type=Path)
    args = parser.parse_args()
    token = args.token_file.read_text(encoding="utf-8").strip()
    if len(token) < 32 or any(c.isspace() for c in token):
        raise ValueError("invalid token file")
    application = JudgeApplication()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(application, token))
    server.daemon_threads = True
    print(f"Desktop Docker judge ready on 127.0.0.1:{args.port}; token kept in file", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
