"""Runs ONLY inside Docker. Inputs never contain tests or expected answers."""
import contextlib
import io
import json
import resource
import signal
import sys


class OutputLimit(Exception):
    pass


class BoundedOutput(io.StringIO):
    def write(self, text):
        if self.tell() + len(text) > 32768:
            raise OutputLimit()
        return super().write(text)


def run(payload):
    resource.setrlimit(resource.RLIMIT_AS, (256 * 1024**2, 256 * 1024**2))
    resource.setrlimit(resource.RLIMIT_CPU, (3, 4))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
    if payload.get("mode") == "sizeof":
        return {"status": "ok", "value": encode(sys.getsizeof(decode(payload["value"])))}
    def timed_out(*_):
        raise TimeoutError()
    signal.signal(signal.SIGALRM, timed_out)
    signal.setitimer(signal.ITIMER_REAL, payload["seconds"])
    output = BoundedOutput()
    try:
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(BoundedOutput()):
            env = {"__name__": "__candidate__"}
            exec(compile(payload["code"], "<candidate>", "exec"), env)
            args = decode(payload["args"])
            kwargs = decode(payload["kwargs"])
            result = env[payload["entry_point"]](*args, **kwargs)
            encoded = encode(result)
        return {"status": "ok", "value": encoded}
    except TimeoutError:
        return {"status": "timeout"}
    except MemoryError:
        return {"status": "memory_limit"}
    except OutputLimit:
        return {"status": "output_limit"}
    except BaseException as exc:
        # Exception text may be adversarial/huge; a bounded type name is enough.
        return {"status": "runtime_error", "error_type": type(exc).__name__[:100]}
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)


payload = json.load(sys.stdin)
answer = run(payload)
serialized = json.dumps(answer, allow_nan=False)
if len(serialized) > 65536:
    serialized = '{"status":"output_limit"}'
sys.stdout.write(serialized)
