"""Frozen reward mapping. Infrastructure failures do not have numeric rewards."""
import math

from ..sandbox.client import InfrastructureError
from ..sandbox.judge import FATAL

REWARD_VERSION = "binary-dense-execution-v1"


def rewards(result):
    status = result["status"]
    if status in {"infra_error", "invalid", "unsupported_test"}:
        raise InfrastructureError("Invalid judgement cannot be assigned a reward")
    total, passed = result["total_tests"], result["passed_tests"]
    if type(total) is not int or type(passed) is not int or total <= 0 or not 0 <= passed <= total:
        raise ValueError("invalid test counts")
    if status not in FATAL | {"pass", "wrong_answer", "runtime_error"}:
        raise ValueError("unknown judgement status")
    if (status == "pass") != (passed == total):
        raise ValueError("inconsistent pass judgement")
    if not result["syntax_valid"] and status != "syntax_error":
        raise ValueError("inconsistent syntax judgement")
    q = passed / total
    all_pass = status == "pass"
    binary = float(all_pass)
    dense = 0.0 if status in FATAL else 0.1 * int(result["syntax_valid"]) + 0.7 * q + 0.2 * int(all_pass)
    return {"reward_version": REWARD_VERSION, "binary": binary,
            "dense": min(1.0, dense), "test_pass_fraction": q,
            "all_pass": all_pass}


def group_metrics(values):
    if not values or any(not math.isfinite(v) for v in values):
        raise ValueError("invalid reward group")
    mean = sum(values) / len(values)
    variance = sum((v - mean)**2 for v in values) / len(values)
    return {"count": len(values), "mean": mean, "variance": variance,
            "zero_variance": max(values) == min(values)}
