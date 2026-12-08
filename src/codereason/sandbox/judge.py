"""Trusted test adapter and comparator. No candidate code executes in this process."""
import ast
import hashlib
import json
import re
import time

from .client import InfrastructureError
from .protocol import VERSION, decode

ALLOWED_IMPORTS = {
    "__future__", "math", "cmath", "collections", "itertools", "functools", "heapq",
    "bisect", "statistics", "re", "string", "typing", "operator", "random", "decimal",
    "fractions", "array", "copy", "json", "datetime", "calendar", "hashlib", "textwrap", "sys",
}
FATAL = {"syntax_error", "security_violation", "timeout", "memory_limit", "output_limit"}


class UnsupportedTest(ValueError):
    pass


def extract_code(completion):
    if not isinstance(completion, str) or len(completion.encode()) > 65536:
        raise ValueError("completion limit/type")
    text = completion.strip()
    if "```" in text:
        match = re.fullmatch(r"```(?:python|py)?\s*\n(.*?)\n```", text, re.S | re.I)
        if not match or "```" in match.group(1):
            raise ValueError("ambiguous fenced code")
        text = match.group(1)
    if not text:
        raise ValueError("empty code")
    return text


def security_policy(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(a.name.split(".")[0] not in ALLOWED_IMPORTS for a in node.names):
                return False
        elif isinstance(node, ast.ImportFrom):
            if node.level or (node.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                return False
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in {"eval", "exec", "compile", "open", "__import__", "breakpoint", "input"}:
                return False
    return True


def literal(node, sizeof=None):
    """Small AST interpreter for source tests, never Python eval/exec."""
    if isinstance(node, ast.Constant) and type(node.value) in (str, int, float, complex, bool, type(None)):
        return node.value
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        values = [literal(v, sizeof) for v in node.elts]
        return {ast.List: list, ast.Tuple: tuple, ast.Set: set}[type(node)](values)
    if isinstance(node, ast.Dict) and all(k is not None for k in node.keys):
        return {literal(k, sizeof): literal(v, sizeof) for k, v in zip(node.keys, node.values)}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = literal(node.operand, sizeof)
        if type(value) not in (int, float, complex):
            raise UnsupportedTest("non-numeric unary operand")
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return literal(node.left, sizeof) + literal(node.right, sizeof)
    if isinstance(node,ast.BinOp) and isinstance(node.op,ast.Div):
        left,right=literal(node.left,sizeof),literal(node.right,sizeof)
        if type(left) not in (int,float) or type(right) not in (int,float) or right==0:
            raise UnsupportedTest('unsupported literal division')
        return left/right
    if isinstance(node, ast.Name) and node.id in {"str", "float", "int", "bool"}:
        return {"str": str, "float": float, "int": int, "bool": bool}[node.id]
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name) and node.func.value.id == "sys"
            and node.func.attr == "getsizeof" and len(node.args) == 1 and not node.keywords):
        value = literal(node.args[0], sizeof)
        # Dry-run validates syntax; actual oracle runs separately in the pinned image.
        return sizeof(value) if sizeof else 0
    raise UnsupportedTest("unsupported test expression: " + type(node).__name__)


def adapt_test(text, entry_point, sizeof=None):
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        raise UnsupportedTest("test syntax") from exc
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
        raise UnsupportedTest("expected single assert")
    comparison = tree.body[0].test
    if (not isinstance(comparison, ast.Compare) or len(comparison.ops) != 1
            or not isinstance(comparison.ops[0], ast.Eq)):
        raise UnsupportedTest("expected one equality")
    left = comparison.left
    wrapper = None
    if (isinstance(left, ast.Call) and isinstance(left.func, ast.Name)
            and left.func.id == "int" and len(left.args) == 1 and not left.keywords):
        wrapper, left = "int", left.args[0]
    if not (isinstance(left, ast.Call) and isinstance(left.func, ast.Name) and left.func.id == entry_point):
        raise UnsupportedTest("expected direct entry call")
    if any(keyword.arg is None for keyword in left.keywords):
        raise UnsupportedTest("expanded kwargs")
    return {"args": tuple(literal(a, sizeof) for a in left.args),
            "kwargs": {kw.arg: literal(kw.value, sizeof) for kw in left.keywords},
            "expected": literal(comparison.comparators[0], sizeof), "wrapper": wrapper}


def validate_task(task):
    if not task.get("tests"):
        raise UnsupportedTest("empty test list")
    if task.get('fixture_types'):
        from .fixtures import transformed_tests
        for test in transformed_tests(task):adapt_test(test,task['entry_point'])
        return
    if task.get("test_setup_code", "").strip():
        raise UnsupportedTest("setup needs a trusted fixture adapter")
    for test in task["tests"]:
        adapt_test(test, task["entry_point"])


def equal(actual, expected):
    # Preserve source Python == semantics including exact floats, set and dict keys.
    # No tolerance, list/tuple coercion, or constant-output/printed-PASS shortcuts.
    return bool(actual == expected)


def evaluate(completion, task, backend):
    started = time.monotonic()
    validate_task(task)
    tests=task['tests']
    if task.get('fixture_types'):
        from .fixtures import transformed_tests
        tests=transformed_tests(task)
    result = {"protocol_version": VERSION, "task_id": task["task_id"],
              "syntax_valid": False, "total_tests": len(task["tests"]), "passed_tests": 0,
              "status": "syntax_error", "per_test_status": [],
              "tests_sha256": hashlib.sha256(json.dumps(task["tests"], ensure_ascii=False).encode()).hexdigest()}
    try:
        code = extract_code(completion)
        tree = ast.parse(code)
    except (ValueError, SyntaxError):
        code = None
    if code is not None:
        result["syntax_valid"] = True
        if not security_policy(tree):
            result["status"] = "security_violation"
        else:
            result["status"] = "pass"
            for index, text in enumerate(tests):
                plan = adapt_test(text, task["entry_point"], backend.sizeof)
                response = (backend.call_fixture(code,task['entry_point'],plan['args'],plan['kwargs'],task['fixture_types'])
                            if task.get('fixture_types') else backend.call(code, task["entry_point"], plan["args"], plan["kwargs"]))
                status = response["status"]
                if status == "ok":
                    actual = decode(response["value"])
                    try:
                        if plan["wrapper"] == "int":
                            actual = int(actual)
                        status = "pass" if equal(actual, plan["expected"]) else "wrong_answer"
                    except (ValueError, TypeError, OverflowError):
                        status = "runtime_error"
                result["per_test_status"].append({"test_index": index, "status": status,
                                                   "error_type": response.get("error_type"),
                                                   "actual_preview": repr(actual)[:500] if response["status"] == "ok" else None,
                                                   "expected_preview": repr(plan["expected"])[:500]})
                result["passed_tests"] += status == "pass"
                if status in FATAL:
                    result["status"] = status
                    break
                if status != "pass":
                    result["status"] = "runtime_error" if status == "runtime_error" else "wrong_answer"
    completed = len(result["per_test_status"])
    result["per_test_status"].extend({"test_index": i, "status": "skipped", "error_type": None}
                                     for i in range(completed, result["total_tests"]))
    result["duration_ms"] = round((time.monotonic() - started) * 1000, 3)
    return result
