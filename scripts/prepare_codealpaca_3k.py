"""Copy the original 3,069 test-passed records and create a grouped 95/5 split.

No records are filtered or rewritten. Candidate code is never executed.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import shutil

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/llm_judge/case5_test_passed.jsonl"
DEST = ROOT / "data/processed/CodeAlpaca-3K"
MANIFEST = ROOT / "data/manifests/codealpaca_3k.split.json"
SOURCE_SHA256 = "dc4ac5d6fe0db0bf11cc9eb802e409e3bb45fc38a269d0064b62b4cffbb37b6a"
SEED = 42


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key_hash(record: dict) -> str:
    return hashlib.sha256(json.dumps(record, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def group_keys(record: dict):
    normalize = lambda value: re.sub(r"\s+", " ", value).strip()
    return [("prompt", normalize(record["instruction"] + "\0" + record["input"])),
            ("answer", normalize(record["output"]))]


def write_json(path: Path, value: dict):
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    temporary.replace(path)


def main():
    if file_hash(SOURCE) != SOURCE_SHA256:
        raise ValueError("Original 3,069-record source changed; review before creating a new split")
    with SOURCE.open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    if len(records) != 3069 or not all(
        set(row) == {"instruction", "input", "output"}
        and all(isinstance(value, str) for value in row.values())
        and row["instruction"].strip() and row["output"].strip() for row in records
    ):
        raise ValueError("Unexpected source size or schema")
    if len({key_hash(row) for row in records}) != len(records):
        raise ValueError("Exact duplicates need explicit treatment before splitting")

    parents = list(range(len(records)))

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    seen_keys = {}
    for index, row in enumerate(records):
        for key in group_keys(row):
            if key in seen_keys:
                parents[find(index)] = find(seen_keys[key])
            else:
                seen_keys[key] = index
    roots = [find(index) for index in range(len(records))]
    sizes = Counter(roots)
    shuffled_groups = list(sizes)
    random.Random(SEED).shuffle(shuffled_groups)
    target = round(len(records) * 0.05)
    test_roots = set()
    count = 0
    for root in shuffled_groups:
        if count + sizes[root] <= target:
            test_roots.add(root)
            count += sizes[root]
    selected = {"train": [], "test": []}
    for index, root in enumerate(roots):
        selected["test" if root in test_roots else "train"].append(index)
    for split, indices in selected.items():
        random.Random(f"{SEED}:{split}").shuffle(indices)

    DEST.mkdir(parents=True, exist_ok=True)
    all_tmp = DEST / "all.jsonl.partial"
    shutil.copyfile(SOURCE, all_tmp)
    if file_hash(all_tmp) != SOURCE_SHA256:
        raise AssertionError("Source copy is not byte-identical")
    temporary_paths = {}
    for split, indices in selected.items():
        path = DEST / f"{split}.jsonl.partial"
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            for index in indices:
                stream.write(json.dumps(records[index], ensure_ascii=False) + "\n")
        temporary_paths[split] = path

    loaded, keys, fingerprints = {}, {}, {}
    for split, path in temporary_paths.items():
        with path.open(encoding="utf-8") as stream:
            loaded[split] = [json.loads(line) for line in stream]
        if loaded[split] != [records[index] for index in selected[split]]:
            raise AssertionError("Exported contents changed")
        fingerprints[split] = {key_hash(row) for row in loaded[split]}
        keys[split] = {key for row in loaded[split] for key in group_keys(row)}
    if fingerprints["train"] & fingerprints["test"] or keys["train"] & keys["test"]:
        raise AssertionError("Train/test share a record, normalized prompt or normalized answer")
    if Counter(key_hash(row) for row in loaded["train"] + loaded["test"]) != Counter(map(key_hash, records)):
        raise AssertionError("Split union differs from source")
    if file_hash(SOURCE) != SOURCE_SHA256:
        raise AssertionError("Original source changed")

    artifacts = []
    for name, path, rows in [("all", all_tmp, len(records))] + [
        (split, path, len(selected[split])) for split, path in temporary_paths.items()
    ]:
        final = DEST / f"{name}.jsonl"
        artifacts.append({"path": final.relative_to(ROOT).as_posix(), "rows": rows,
                          "bytes": path.stat().st_size, "sha256": file_hash(path)})
        path.replace(final)
    manifest = {
        "dataset": "CodeAlpaca-3K", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": {"path": SOURCE.relative_to(ROOT).as_posix(), "rows": len(records),
                   "sha256": SOURCE_SHA256, "original_unchanged": True},
        "artifacts": artifacts,
        "schema": {"instruction": "string", "input": "string", "output": "string"},
        "split": {"seed": SEED, "requested_train_fraction": 0.95, "requested_test_fraction": 0.05,
                  "train_rows": len(selected["train"]), "test_rows": len(selected["test"]),
                  "group_count": len(sizes), "largest_group_rows": max(sizes.values()),
                  "group_keys": ["Whitespace-normalized instruction+input", "Whitespace-normalized output"],
                  "algorithm": "Union shared keys transitively, seed42 shuffle groups, assign whole groups to 5% test target; shuffle rows within each split",
                  "train_source_lines": [index + 1 for index in selected["train"]],
                  "test_source_lines": [index + 1 for index in selected["test"]]},
        "verification": {"all_copy_byte_identical_to_source": True, "split_union_equals_source": True,
                         "exact_record_overlap": 0, "declared_group_key_overlap": 0,
                         "exported_records_reread_and_compared": True},
        "records_filtered_or_rewritten": False,
        "known_caveats": [
            "This preserves the original 3,069 records, including original result labels on source lines 457,792,1092; those three were excluded from the separate large merged dataset",
            "Passing existing tests does not prove correctness for all inputs; no new logic review or execution performed here",
            "This small split is independent of CodeAlpaca-KodCode's large split: do not use its test set as an independent benchmark for a model trained on the large training set",
            "Normalized-key grouping does not detect every semantic near-duplicate"],
    }
    write_json(MANIFEST, manifest)
    print(json.dumps({"artifacts": artifacts, "groups": len(sizes),
                      "train": len(selected["train"]), "test": len(selected["test"]),
                      "manifest": MANIFEST.relative_to(ROOT).as_posix()}), flush=True)


if __name__ == "__main__":
    main()
