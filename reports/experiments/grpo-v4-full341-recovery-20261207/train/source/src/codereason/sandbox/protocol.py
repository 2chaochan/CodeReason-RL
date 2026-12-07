"""Bounded, typed JSON values. No pickle, eval or dynamic imports on the host."""
import math

VERSION = "execution-judge-v1"
TYPES = {"str": str, "float": float, "int": int, "bool": bool}


def encode(value, depth=0):
    if depth > 40:
        raise ValueError("value nesting limit")
    if value is None or type(value) in (str, bool, int):
        if isinstance(value, str) and len(value) > 32768:
            raise ValueError("string limit")
        return {"t": "scalar", "v": value}
    if type(value) is float:
        return {"t": "float", "v": repr(value)}
    if type(value) is complex:
        return {"t": "complex", "v": [repr(value.real), repr(value.imag)]}
    if isinstance(value, type) and any(value is t for t in TYPES.values()):
        return {"t": "type", "v": value.__name__}
    if type(value) in (list, tuple, set, frozenset):
        if len(value) > 4096:
            raise ValueError("sequence limit")
        return {"t": type(value).__name__, "v": [encode(x, depth + 1) for x in value]}
    if isinstance(value, dict):
        if len(value) > 4096:
            raise ValueError("mapping limit")
        return {"t": "dict", "v": [[encode(k, depth + 1), encode(v, depth + 1)] for k, v in value.items()]}
    raise ValueError("unsupported returned type: " + type(value).__name__)


def decode(value, depth=0):
    if depth > 40 or not isinstance(value, dict) or set(value) != {"t", "v"}:
        raise ValueError("invalid wire value")
    tag, content = value["t"], value["v"]
    if tag == "scalar":
        if content is not None and type(content) not in (str, bool, int):
            raise ValueError("invalid scalar")
        if isinstance(content, str) and len(content) > 32768:
            raise ValueError("string limit")
        return content
    if tag == "float":
        if not isinstance(content, str) or len(content) > 64:
            raise ValueError("invalid float")
        return float(content)
    if tag == "type":
        return TYPES[content]
    if tag == "complex":
        if not isinstance(content, list) or len(content) != 2 or any(not isinstance(v, str) or len(v) > 64 for v in content):
            raise ValueError("invalid complex")
        return complex(float(content[0]), float(content[1]))
    if not isinstance(content, list) or len(content) > 4096:
        raise ValueError("invalid collection")
    if tag in ("list", "tuple", "set", "frozenset"):
        constructor = {"list": list, "tuple": tuple, "set": set, "frozenset": frozenset}[tag]
        return constructor(decode(v, depth + 1) for v in content)
    if tag == "dict":
        return {decode(k, depth + 1): decode(v, depth + 1) for k, v in content}
    raise ValueError("unknown wire type")
