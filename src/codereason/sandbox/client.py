"""Local Docker client. One disposable container per test, no host mounts."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import subprocess
import threading
import time
import uuid

from .protocol import VERSION, decode, encode

IMAGE = "registry-1.docker.io/library/python@sha256:9534e5a8e315485d4061ed659af0fd78a284c015f9b73661b41d6bab25604534"


class InfrastructureError(RuntimeError):
    """Must abort/retry a rollout batch, never convert to a model reward."""


@dataclass(frozen=True)
class Limits:
    test_seconds: float = 2.0
    container_seconds: float = 15.0
    output_bytes: int = 131072


class DockerSandbox:
    def __init__(self, limits=None):
        self.limits = limits or Limits()
        directory = Path(__file__).resolve().parent
        self.runner = ((directory / "protocol.py").read_text(encoding="utf-8") + "\n"
                       + (directory / "worker.py").read_text(encoding="utf-8"))

    def preflight(self):
        try:
            version = subprocess.run(["docker", "version", "--format", "{{.Server.Version}}"],
                                     capture_output=True, text=True, timeout=20, check=True).stdout.strip()
            info = json.loads(subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True,
                                             text=True, timeout=20, check=True).stdout)[0]
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            raise InfrastructureError("Docker/image unavailable: " + type(exc).__name__) from None
        probe = self.invoke({"mode": "sizeof", "value": encode((1, 2, 3))})
        if probe["status"] != "ok":
            raise InfrastructureError("Pinned image probe failed")
        return {"docker_server": version, "image": IMAGE, "image_id": info["Id"],
                "runner_sha256": hashlib.sha256(self.runner.encode()).hexdigest(),
                "protocol_version": VERSION, "limits": vars(self.limits)}

    def command(self, name):
        return ["docker", "run", "--pull", "never", "--name", name,
                "--label", "org.codereason.role=rlvr-judge", "-i", "--network", "none",
                "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                "--user", "65534:65534", "--memory", "256m", "--memory-swap", "256m",
                "--cpus", "1", "--pids-limit", "32", "--ipc", "none", "--log-driver", "none",
                IMAGE, "python", "-I", "-B", "-c", self.runner]

    def _remove(self, name):
        try:
            result = subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=15)
            if result.returncode and b"No such container" not in result.stderr:
                raise InfrastructureError("Container cleanup failed")
        except (OSError, subprocess.SubprocessError):
            raise InfrastructureError("Container cleanup unavailable") from None

    def _state(self, name):
        try:
            inspection = subprocess.run(["docker", "inspect", name], capture_output=True,
                                        text=True, timeout=10, check=True)
            state = json.loads(inspection.stdout)[0]["State"]
            if state.get("StartedAt", "0001").startswith("0001") or state.get("Error"):
                raise InfrastructureError("Container was not successfully started")
            return state
        except (OSError, ValueError, KeyError, IndexError, subprocess.SubprocessError):
            raise InfrastructureError("Cannot verify container state") from None

    def invoke(self, payload):
        name = "codereason-rlvr-" + uuid.uuid4().hex
        started = time.monotonic()
        try:
            process = subprocess.Popen(self.command(name), stdin=subprocess.PIPE,
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except OSError:
            raise InfrastructureError("Docker command unavailable") from None
        output, errors = bytearray(), bytearray()
        overflow = threading.Event()
        def drain(pipe, buffer):
            while True:
                chunk = pipe.read(4096)
                if not chunk:
                    return
                if len(buffer) + len(chunk) > self.limits.output_bytes:
                    overflow.set()
                    # Keep draining without allocating more; controller terminates it.
                else:
                    buffer.extend(chunk)
        readers = [threading.Thread(target=drain, args=(pipe, buffer), daemon=True)
                   for pipe, buffer in ((process.stdout, output), (process.stderr, errors))]
        for reader in readers:
            reader.start()
        timed_out = False
        try:
            try:
                process.stdin.write(json.dumps(payload, allow_nan=False).encode())
                process.stdin.close()
            except BrokenPipeError:
                pass
            deadline = started + self.limits.container_seconds
            while process.poll() is None:
                if overflow.is_set() or time.monotonic() > deadline:
                    timed_out = not overflow.is_set()
                    break
                time.sleep(0.02)
            if process.poll() is None:
                if timed_out:
                    self._state(name)
                self._remove(name)
                process.kill()
            process.wait(timeout=5)
            for reader in readers:
                reader.join(timeout=5)
            if overflow.is_set():
                return {"status": "output_limit"}
            if timed_out:
                # Startup was verified above; confirm the engine is still available.
                try:
                    subprocess.run(["docker", "info", "--format", "{{.OSType}}"],
                                   capture_output=True, timeout=10, check=True)
                except (OSError, subprocess.SubprocessError):
                    raise InfrastructureError("Docker became unavailable during timeout") from None
                return {"status": "timeout"}
            if process.returncode in (125, 126, 127):
                raise InfrastructureError("Container launch failed (Docker exit " + str(process.returncode) + ")")
            if process.returncode != 0:
                state = self._state(name)
                if state.get("Running") or state.get("ExitCode") != process.returncode:
                    raise InfrastructureError("Docker client disconnected from candidate execution")
                status = "timeout" if process.returncode in (137, 152) else "runtime_error"
                if state.get("OOMKilled"):
                    status = "memory_limit"
                return {"status": status,
                        "error_type": "container_exit_" + str(process.returncode)}
            try:
                response = json.loads(bytes(output))
                allowed = {"ok", "runtime_error", "timeout", "memory_limit", "output_limit"}
                if not isinstance(response, dict) or response.get("status") not in allowed:
                    raise ValueError("invalid response")
                if response["status"] == "ok":
                    decode(response["value"])
                return response
            except (ValueError, KeyError, TypeError, OverflowError, RecursionError):
                return {"status": "runtime_error", "error_type": "invalid_candidate_response"}
        finally:
            self._remove(name)
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)
            for reader in readers:
                reader.join(timeout=5)
            process.stdout.close()
            process.stderr.close()

    def call(self, code, entry_point, args, kwargs):
        return self.invoke({"code": code, "entry_point": entry_point,
                            "args": encode(args), "kwargs": encode(kwargs),
                            "seconds": self.limits.test_seconds})

    def sizeof(self, value):
        result = self.invoke({"mode": "sizeof", "value": encode(value)})
        if result["status"] != "ok":
            raise InfrastructureError("Trusted sizeof oracle unavailable")
        return decode(result["value"])

    def call_fixture(self,code,entry_point,args,kwargs,fixture_types):
        return self.invoke({'code':code,'entry_point':entry_point,'args':encode(args),'kwargs':encode(kwargs),
                            'seconds':self.limits.test_seconds,'fixture_types':fixture_types})
