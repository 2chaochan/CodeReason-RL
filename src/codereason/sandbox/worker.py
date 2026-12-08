"""Runs ONLY inside Docker. Inputs never contain tests or expected answers."""
import contextlib
import io
import json
import resource
import signal
import sys
import math


class OutputLimit(Exception):
    pass


class BoundedOutput(io.StringIO):
    def write(self, text):
        if self.tell() + len(text) > 32768:
            raise OutputLimit()
        return super().write(text)


def run(payload):
    resource.setrlimit(resource.RLIMIT_AS, (256 * 1024**2, 256 * 1024**2))
    cpu=max(3,math.ceil(payload.get('seconds',2))+1)
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu+1))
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
            if payload.get('fixture_types'):
                class Pair:
                    def __init__(self,a,b):self.a,self.b=a,b
                class Node:
                    def __init__(self,data):self.data,self.left,self.right=data,None,None
                types={'Pair':Pair,'Node':Node}
                for name in payload['fixture_types']:env[name]=types[name]
            exec(compile(payload["code"], "<candidate>", "exec"), env)
            args = decode(payload["args"])
            kwargs = decode(payload["kwargs"])
            if payload.get('fixture_types'):
                def restore(value):
                    if isinstance(value,dict) and set(value)=={'__codereason_fixture__','args','attrs'}:
                        name=value['__codereason_fixture__']
                        if name not in payload['fixture_types']:raise ValueError('Unknown input fixture')
                        obj=env[name](*[restore(x) for x in value['args']])
                        for k,v in value['attrs'].items():setattr(obj,k,restore(v))
                        return obj
                    if isinstance(value,dict):return {k:restore(v) for k,v in value.items()}
                    if isinstance(value,(list,tuple)):return type(value)(restore(v) for v in value)
                    return value
                args,kwargs=restore(args),restore(kwargs)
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
