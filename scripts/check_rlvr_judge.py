"""Run actual Docker acceptance checks and save source-bound evidence."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from codereason.sandbox.factory import function_sandbox,engine


def implementation_hashes():
    paths = sorted((ROOT / "src/codereason/sandbox").glob("*.py"))
    paths += sorted((ROOT / "src/codereason/rewards").glob("*.py"))
    paths += [ROOT / "tests/test_rlvr_judge.py", ROOT / "tests/test_sandboxfusion.py", ROOT / "configs/rlvr_judge.json"]
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.output_dir is None:args.output_dir=ROOT/('outputs/sandboxfusion/judge-acceptance' if engine()=='sandboxfusion' else 'outputs/grpo-judge-acceptance')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    os.environ['RLVR_FUSION_TESTS' if engine()=='sandboxfusion' else 'RLVR_DOCKER_TESTS']='1'
    runtime = function_sandbox().preflight()
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern='test_sandboxfusion.py' if engine()=='sandboxfusion' else 'test_rlvr_judge.py')
    stream = io.StringIO()
    started = time.monotonic()
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    report = {"passed": result.wasSuccessful() and not result.skipped,
              "tests_run": result.testsRun, "failures": len(result.failures),
              "errors": len(result.errors), "skipped": len(result.skipped),
              "wall_seconds": round(time.monotonic() - started, 3),
              "runtime": runtime, "implementation_hashes": implementation_hashes()}
    (args.output_dir / "acceptance.log").write_text(stream.getvalue(), encoding="utf-8", newline="\n")
    (args.output_dir / "acceptance.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(stream.getvalue())
    print(json.dumps(report))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
