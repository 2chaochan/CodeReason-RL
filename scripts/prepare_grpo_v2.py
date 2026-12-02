"""Freeze training-only adaptive curriculum and reviewed tests with Docker evidence.

Reuses the frozen v1 validation bytes. Never reads validation model predictions,
MBPP test or HumanEval. All reference/candidate execution happens in Docker.
"""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from grpo.common import digest, fingerprint, load_data, read_json, write_json
from grpo.curation import additional_cases
from grpo.backend import LocalJudge
from codereason.rewards.execution import rewards
from codereason.sandbox.judge import adapt_test

DEST = ROOT / "data/processed/MBPP-GRPO-v2"
REPORT = ROOT / "reports/experiments/grpo-data-v2-20261202"
PRIOR = ROOT / "reports/experiments/grpo4090-20261202/dense"
QUARANTINE = {"mbpp_train_743": "Right-rotation contract conflicts with reference/tests: m!=n loses or duplicates elements; requires a separate semantic repair."}


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False, allow_nan=False)+"\n" for r in rows), encoding="utf-8", newline="\n")


def select(rows, rollouts):
    known = {r["task_id"]: r for r in rows}
    groups = defaultdict(list)
    for r in rollouts:
        if r["task_id"] not in known:
            raise ValueError("Only v1 training observations are allowed")
        if r["judgement"]["total_tests"] != len(known[r["task_id"]]["tests"]):
            raise ValueError("Prior test count mismatch")
        groups[r["task_id"]].append(r)
    strata = defaultdict(list)
    for r in rows:
        identifier = r["task_id"]
        g = groups.get(identifier, [])
        if g and len(g) != 8:
            raise ValueError("Expected one complete eight-candidate observation per task")
        if identifier in QUARANTINE:
            category = "quarantined_contract"
        elif not g:
            category = "unseen"
        elif len({x["selected_reward"] for x in g}) > 1:
            category = "active"
        elif all(x["judgement"]["passed_tests"] == 3 for x in g):
            category = "all_pass"
        elif all(x["judgement"]["passed_tests"] == 0 for x in g):
            category = "all_zero"
        else:
            category = "same_partial"
        strata[category].append(identifier)
    quotas = {"active": None, "same_partial": None, "all_pass": 32, "all_zero": 24, "unseen": None, "quarantined_contract": 0}
    audit = []
    for category, identifiers in sorted(strata.items()):
        ordered = sorted(identifiers, key=lambda i: fingerprint({"seed": 42, "task_id": i}))
        selected = set(ordered if quotas[category] is None else ordered[:quotas[category]])
        for identifier in sorted(identifiers):
            audit.append({"task_id": identifier, "stratum": category, "selected": identifier in selected,
                          "sampling_weight": (3 if category == "active" else 2 if category == "same_partial" else 1) if identifier in selected else 0,
                          "observations": len(groups.get(identifier, [])),
                          "reason": QUARANTINE.get(identifier, "train-only prior rollout stratum; deterministic seed-42 quota")})
    return audit


def main():
    splits, parent = load_data()
    rollouts = jsonl(PRIOR / "rollouts.jsonl")
    prior_run = read_json(PRIOR / "run.json")
    if prior_run["identity"]["data"] != parent:
        raise ValueError("Prior experiment used different source data")
    audit = select(splits["train"], rollouts)
    decision = {r["task_id"]: r for r in audit}
    catalog = additional_cases()
    train = []
    review = []
    for row in splits["train"]:
        d = decision[row["task_id"]]
        if not d["selected"]:
            continue
        r = copy.deepcopy(row)
        r.update(sampling_weight=d["sampling_weight"], curriculum_stratum=d["stratum"], dataset_version="v2")
        if r["source_task_id"] in catalog:
            spec = catalog[r["source_task_id"]]
            plans = [adapt_test(t, r["entry_point"]) for t in r["tests"]]
            added = []
            for args, expected in spec["cases"]:
                if any(p["args"] == args and p["expected"] == expected for p in plans):
                    continue
                assertion = f"assert {r['entry_point']}({', '.join(repr(a) for a in args)}) == {expected!r}"
                adapt_test(assertion, r["entry_point"])
                if assertion not in added:
                    added.append(assertion)
            r["original_tests_count"] = len(r["tests"])
            r["tests"] += added
            r["additional_test_contract"] = spec["contract"]
            review.append({"task_id": r["task_id"], "contract": spec["contract"], "additional_tests": added})
        train.append(r)
    if len(review) != len(catalog):
        raise ValueError("Augmentation catalog contains an unselected/non-training task")
    binding = {"parent": parent, "prior_run_sha256": digest(PRIOR / "run.json"),
               "prior_rollouts_sha256": digest(PRIOR / "rollouts.jsonl"),
               "builder_sha256": digest(Path(__file__)), "curation_sha256": digest(ROOT / "grpo/curation.py"),
               "selection_sha256": fingerprint(audit), "test_review_sha256": fingerprint(review)}
    backend = LocalJudge()
    binding["judge"] = backend.identity
    bound = fingerprint(binding)
    REPORT.mkdir(parents=True, exist_ok=True)
    cache = REPORT / "references.jsonl"
    completed = {}
    if cache.exists():
        for item in jsonl(cache):
            if item["fingerprint"] != bound:
                raise ValueError("Existing evidence belongs to another curation; use a new report directory")
            completed[item["task_id"]] = item
    def check(row):
        result = backend.batch([(row["reference_code"], row)])[0]
        return {"task_id": row["task_id"], "fingerprint": bound, "record_sha256": fingerprint(row), "result": result}
    pending = [r for r in train if r["task_id"] not in completed]
    # One outer pool; LocalJudge's batch contains one item, avoiding nested test parallelism.
    with ThreadPoolExecutor(max_workers=4) as pool, cache.open("a", encoding="utf-8", newline="\n") as stream:
        for item in pool.map(check, pending):
            completed[item["task_id"]] = item
            stream.write(json.dumps(item, ensure_ascii=False)+"\n")
            stream.flush()
            if len(completed)%10 == 0:
                print(json.dumps({"references_completed": len(completed), "total": len(train)}), flush=True)
    for r in train:
        item = completed[r["task_id"]]
        if item["record_sha256"] != fingerprint(r) or item["result"]["status"] != "pass":
            raise ValueError("Reference disagrees with reviewed contract: " + r["task_id"])
        r["reference_validation"] = "all_training_tests_passed"
        r["reference_validation_fingerprint"] = bound
    write_jsonl(cache, [completed[r["task_id"]] for r in train])
    write_jsonl(DEST / "train.jsonl", train)
    # Reuse the EXACT original validation bytes and its original validation receipt.
    (DEST / "validation.jsonl").write_bytes((ROOT / "data/processed/MBPP-GRPO-Verified/validation.jsonl").read_bytes())
    write_jsonl(DEST / "selection.jsonl", audit)
    write_jsonl(REPORT / "test-review.jsonl", review)
    manifest = {"dataset_version": "v2", "ready_for_training": True, "fingerprint": bound, "binding": binding,
                "counts": {"train": len(train), "validation": len(splits["validation"])},
                "sampling_slots": sum(r["sampling_weight"] for r in train),
                "selected_strata": dict(Counter(r["curriculum_stratum"] for r in train)),
                "augmented_tasks": len(review), "additional_tests": sum(len(r["additional_tests"]) for r in review),
                "reference_tests_passed": sum(x["result"]["total_tests"] for x in completed.values()),
                "validation_reference_fingerprint": parent["reference_fingerprint"],
                "artifacts": [{"path": p.relative_to(ROOT).as_posix(), "sha256": digest(p)} for p in
                              [DEST/"train.jsonl", DEST/"validation.jsonl", DEST/"selection.jsonl", cache, REPORT/"test-review.jsonl"]],
                "limitations": "Adaptive curriculum uses the first dense run's on-policy training observations, not stationary SFT difficulty; weighted slots are not additional independent tasks. Test expansion covers only reviewed training contracts; no generalization claim."}
    write_json(ROOT / "data/manifests/mbpp_grpo.v2.json", manifest)
    print(json.dumps({k:manifest[k] for k in ("counts", "sampling_slots", "selected_strata", "augmented_tasks", "additional_tests", "reference_tests_passed")}), flush=True)


if __name__ == "__main__":
    main()
