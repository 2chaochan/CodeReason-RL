"""Offline training-candidate replay on the already frozen additional tests."""
from collections import defaultdict
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from grpo.common import append_json, digest, fingerprint, load_data, read_json, write_json
from grpo.backend import LocalJudge
from codereason.rewards.execution import rewards
from codereason.sandbox.judge import FATAL


def main():
    splits, identity = load_data("v2")
    manifest = read_json(ROOT / "data/manifests/mbpp_grpo.v2.json")
    tasks = {r["task_id"]:r for r in splits["train"] if "original_tests_count" in r}
    source = ROOT / "reports/experiments/grpo4090-20261202/dense/rollouts.jsonl"
    groups = defaultdict(list)
    for line in source.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["task_id"] in tasks:
            groups[r["task_id"]].append(r)
    directory = ROOT / "reports/experiments/grpo-data-v2-20261202"
    evidence = directory / "candidate-replay.jsonl"
    bound = fingerprint({"data": identity, "source_sha256": digest(source), "replay_sha256": digest(Path(__file__))})
    cache = {}
    if evidence.exists():
        for line in evidence.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            if item["fingerprint"] != bound:
                raise ValueError("Stale replay cache")
            cache[item["key"]] = item
    backend = LocalJudge()
    unique = {}
    for identifier, group in groups.items():
        task = copy.deepcopy(tasks[identifier])
        task["tests"] = task["tests"][task["original_tests_count"]:]
        for r in group:
            key = fingerprint({"task_id":identifier, "completion":r["completion"]})
            unique[key] = (r["completion"], task)
    pending = [(key, request) for key, request in unique.items() if key not in cache]
    # LocalJudge provides its own fixed four-worker pool. Persist each small batch.
    for start in range(0, len(pending), 4):
        chunk = pending[start:start+4]
        results = backend.batch([request for key, request in chunk])
        for (key, request), result in zip(chunk, results):
            item = {"fingerprint":bound, "key":key, "task_id":request[1]["task_id"], "result":result}
            cache[key] = item
            append_json(evidence, item)
        print(json.dumps({"unique_candidates_replayed":len(cache), "total":len(unique)}), flush=True)
    details = []
    broken = old_pass = old_variety = new_variety = 0
    new_active = 0
    for identifier, group in sorted(groups.items()):
        old_rewards, new_rewards = [], []
        for r in group:
            key = fingerprint({"task_id":identifier, "completion":r["completion"]})
            extra = cache[key]["result"]
            combined = copy.deepcopy(r["judgement"])
            combined["total_tests"] += extra["total_tests"]
            combined["passed_tests"] += extra["passed_tests"]
            if combined["status"] not in FATAL:
                if extra["status"] in FATAL or combined["status"] == "pass":
                    combined["status"] = extra["status"]
            was_pass = r["rewards"]["all_pass"]
            old_pass += was_pass
            broken += was_pass and extra["status"] != "pass"
            old_rewards.append(r["selected_reward"])
            new_rewards.append(rewards(combined)["dense"])
        old_variety += len(set(old_rewards))
        new_variety += len(set(new_rewards))
        new_active += len(set(new_rewards)) > 1
        details.append({"task_id":identifier, "old_dense_rewards":old_rewards, "expanded_dense_rewards":new_rewards})
    report = {"binding":bound, "dataset":identity, "training_tasks":len(groups),
              "candidate_occurrences":sum(map(len, groups.values())), "unique_candidates_executed":len(unique),
              "original_all_pass_occurrences":old_pass, "original_pass_broken_by_extra_tests":broken,
              "old_sum_distinct_dense_values":old_variety, "expanded_sum_distinct_dense_values":new_variety,
              "expanded_nonzero_groups":new_active, "groups":details,
              "scope":"Offline replay of prior training candidates only. Tests frozen before replay; no validation/test predictions used. This is neither a new model score nor proof that online GRPO improves."}
    write_json(directory / "replay-summary.json", report)
    print(json.dumps({k:v for k,v in report.items() if k not in ("groups", "dataset")}), flush=True)


if __name__ == "__main__":
    main()
