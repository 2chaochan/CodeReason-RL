"""Validate reference solutions in Docker, then export a separate verified dataset.

Requires passing source-bound Docker acceptance evidence. No final-test scoring.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
from datetime import datetime, timezone
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_mbpp_grpo import object_hash, sha256, write_json, write_jsonl
from check_rlvr_judge import implementation_hashes
from codereason.sandbox.client import DockerSandbox, InfrastructureError, Limits, IMAGE
from codereason.sandbox.factory import function_sandbox,engine
from codereason.sandbox.judge import evaluate, validate_task, UnsupportedTest
from codereason.rewards.execution import rewards, REWARD_VERSION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--acceptance", type=Path)
    parser.add_argument("--limit", type=int, help="Smoke only; never publishes the full verified dataset")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.acceptance is None:args.acceptance=ROOT/('outputs/sandboxfusion/judge-acceptance/acceptance.json' if engine()=='sandboxfusion' else 'outputs/grpo-judge-acceptance/acceptance.json')
    args.run_dir = args.run_dir.resolve()
    if args.limit is not None and args.limit <= 0:
        parser.error("limit must be positive")
    acceptance = json.loads(args.acceptance.read_text(encoding="utf-8"))
    if not acceptance["passed"] or acceptance["implementation_hashes"] != implementation_hashes():
        raise ValueError("Run current scripts/check_rlvr_judge.py acceptance first")
    config_path = ROOT / "configs/rlvr_judge.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if (engine()=='docker' and config["image"] != IMAGE) or config["reward_version"] != REWARD_VERSION:
        raise ValueError("Judge config does not match implementation")
    backend = function_sandbox(Limits(**config["limits"]))
    runtime = backend.preflight()
    if runtime != acceptance["runtime"]:
        raise ValueError("Acceptance runtime differs; rerun acceptance")
    prepared_path = ROOT / "data/manifests/mbpp_grpo.prepared.json"
    prepared = json.loads(prepared_path.read_text(encoding="utf-8"))
    if prepared["validation"]["tokenizer_length_validation"]["status"] != "checked":
        raise ValueError("Prepare with the actual tokenizer before freezing a verified dataset")
    for artifact in prepared["artifacts"]:
        if sha256(ROOT / artifact["path"]) != artifact["sha256"]:
            raise ValueError("Prepared artifact changed: " + artifact["path"])
    rows = []
    for split in ("train", "validation"):
        rows.extend(json.loads(line) for line in (ROOT / f"data/processed/MBPP-GRPO/{split}.jsonl").read_text(encoding="utf-8").splitlines())
    if args.limit:
        rows = rows[:args.limit]
    binding = {"prepared_manifest_sha256": sha256(prepared_path), "config_sha256": sha256(config_path),
               "acceptance_sha256": sha256(args.acceptance), "runtime": runtime,
               "validator_sha256": sha256(Path(__file__)), "limit": args.limit}
    fingerprint = object_hash(binding)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    run_path, evidence_path = args.run_dir / "run.json", args.run_dir / "references.jsonl"
    completed = {}
    if run_path.exists():
        previous = json.loads(run_path.read_text(encoding="utf-8"))
        if not args.resume or previous["fingerprint"] != fingerprint:
            raise ValueError("Existing run: require --resume with identical source/runtime fingerprint")
        if evidence_path.exists():
            for line in evidence_path.read_text(encoding="utf-8").splitlines():
                item = json.loads(line)
                if item["fingerprint"] != fingerprint:
                    raise ValueError("Evidence fingerprint mismatch")
                completed[item["task_id"]] = item
    else:
        if evidence_path.exists():
            raise ValueError("Evidence exists without run metadata")
        write_json(run_path, {"fingerprint": fingerprint, "binding": binding,
                              "started_at_utc": datetime.now(timezone.utc).isoformat()})
    known = {row["task_id"]: row for row in rows}
    for identifier, item in completed.items():
        if identifier not in known or item["record_sha256"] != object_hash(known[identifier]):
            raise ValueError("Stale reference evidence")
    def validate(row):
        try:
            validate_task(row)
        except UnsupportedTest as exc:
            result = {"status": "unsupported_test", "reason": str(exc)}
        else:
            for attempt in range(config["infrastructure_attempts"]):
                try:
                    result = evaluate(row["reference_code"], row, backend)
                    result["rewards"] = rewards(result)
                    break
                except InfrastructureError:
                    if attempt + 1 == config["infrastructure_attempts"]:
                        raise
        return {"task_id": row["task_id"], "split": row["split"], "fingerprint": fingerprint,
                "record_sha256": object_hash(row), "result": result}
    started = time.monotonic()
    pending = [row for row in rows if row["task_id"] not in completed]
    with ThreadPoolExecutor(max_workers=config["workers"]) as pool, evidence_path.open("a", encoding="utf-8", newline="\n") as stream:
        futures = [pool.submit(validate, row) for row in pending]
        for future in as_completed(futures):
            item = future.result()  # Infrastructure failure aborts, no zero reward or publishing.
            completed[item["task_id"]] = item
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
            stream.flush()
            if len(completed) % 10 == 0 or len(completed) == len(rows):
                print(json.dumps({"completed": len(completed), "total": len(rows),
                                  "statuses": dict(Counter(r["result"]["status"] for r in completed.values())),
                                  "seconds": round(time.monotonic() - started, 1)}), flush=True)
    selected = {"train": [], "validation": []}
    excluded = []
    ordered = []
    for row in rows:
        item = completed[row["task_id"]]
        ordered.append(item)
        if item["result"]["status"] == "pass":
            selected[row["split"]].append({**row, "reference_validation": "all_original_tests_passed",
                                            "reference_validation_fingerprint": fingerprint,
                                            "ready_for_training": not bool(args.limit)})
        else:
            excluded.append({"record": row, "judgement": item})
    write_jsonl(evidence_path, ordered)
    destination = args.run_dir / "smoke-data" if args.limit else ROOT / "data/processed/MBPP-GRPO-Verified"
    for split, records in selected.items():
        write_jsonl(destination / f"{split}.jsonl", records)
    write_jsonl(destination / "exclusions.jsonl", excluded)
    manifest = {"fingerprint": fingerprint, "binding": binding,
                "counts": {s: len(records) for s, records in selected.items()},
                "excluded_counts": dict(Counter(r["record"]["split"] for r in excluded)),
                "statuses": dict(Counter(r["result"]["status"] for r in ordered)),
                "validated_records": len(rows), "ready_for_training": not bool(args.limit),
                "run_directory": str(args.run_dir.resolve()),
                "current_invocation_seconds": round(time.monotonic() - started, 3),
                "artifacts": [{"path": p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else str(p),
                               "sha256": sha256(p), "bytes": p.stat().st_size}
                              for p in [destination / "train.jsonl", destination / "validation.jsonl",
                                        destination / "exclusions.jsonl", evidence_path]],
                "scope": "Prepared MBPP train/validation reference solutions only; no benchmark model evaluation or training"}
    write_json(args.run_dir / "summary.json", manifest)
    if not args.limit:
        write_json(ROOT / "data/manifests/mbpp_grpo.verified.json", manifest)
    print(json.dumps({"counts": manifest["counts"], "excluded": manifest["excluded_counts"],
                      "ready_for_training": manifest["ready_for_training"]}), flush=True)


if __name__ == "__main__":
    main()
