"""Prepare pinned MBPP full for GRPO, without executing reference code or tests.

Requires pyarrow. Run from any directory: python scripts/prepare_mbpp_grpo.py
Outputs are static candidates; sandbox reference validation is still required.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import copy
import difflib
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
REVISION = "4bb6404fdc6cacfda99d4ac4205087b89d32030c"
HUMANEVAL_REVISION = "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544"
PROMPT_VERSION = "mbpp-plain-interface-v1"
POLICY_VERSION = "mbpp-grpo-static-v1"
SIZES = {"train": 374, "validation": 90, "test": 500, "prompt": 10}
SFT_HASHES = {
    "train": "bfc64c11a85d48242fb9fc04e4025dc2974b1101637dea33e4a58fc151fbe625",
    "test": "53de20b89adc38b5743f81b7bbebbcaff11c22b5d9eb61a3e7ff051beb3a8171",
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def object_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def normalize(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def code_key(code):
    """Structural equality, ignoring formatting and top-level function names only.

    Preserve constants, operators, variable names, dependencies and statement order.
    This is an audit heuristic, not a proof of semantic equivalence.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    names = {n.name: f"__function_{i}" for i, n in enumerate(tree.body)
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names:
            node.name = names[node.name]
        elif isinstance(node, ast.Name) and node.id in names:
            node.id = names[node.id]
    return ast.dump(tree, include_attributes=False)


def inspect_task(row):
    """Read syntax and interface; never import, compile or execute dataset code."""
    reasons = []
    try:
        tree = ast.parse(row["code"])
        ast.parse(row["test_setup_code"])
        tests = [ast.parse(test) for test in row["test_list"]]
    except (SyntaxError, ValueError):
        return None, ["invalid_python_syntax"]
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    entries = set()
    for test in tests:
        if len(test.body) != 1 or not isinstance(test.body[0], ast.Assert):
            reasons.append("unsupported_test_statement")
        called = {n.func.id for n in ast.walk(test)
                  if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
        match = called & functions.keys()
        if len(match) != 1:
            reasons.append("ambiguous_test_entry_point")
        entries.update(match)
    if not tests:
        reasons.append("no_tests")
    if len(entries) != 1:
        return None, sorted(set(reasons + ["ambiguous_entry_point"]))
    entry = next(iter(entries))
    function = functions[entry]
    # The first protocol supports ordinary function inputs. Classes need explicit
    # public type contracts and trusted fixture construction, not hidden solution code.
    if any(isinstance(n, ast.ClassDef) for n in tree.body):
        reasons.append("custom_class_requires_fixture_adapter")
    if function.decorator_list:
        reasons.append("decorated_entry_requires_adapter")
    if entry_has_yield(function):
        reasons.append("generator_entry_requires_adapter")
    if (function.args.defaults or function.args.kw_defaults
            or any(arg.annotation for arg in (function.args.posonlyargs
                                             + function.args.args + function.args.kwonlyargs))):
        reasons.append("rich_signature_requires_review")
    args = copy.deepcopy(function.args)
    signature = f"def {entry}({ast.unparse(args)}):"
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.add(node.module or "")
    return {"entry_point": entry, "signature": signature,
            "reference_imports": sorted(imports)}, sorted(set(reasons))


def entry_has_yield(function):
    # A nested generator helper does not make the public entry a generator.
    pending = list(function.body)
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.Yield, ast.YieldFrom)):
            return True
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            pending.extend(ast.iter_child_nodes(node))
    return False


def prompt_for(text, signature):
    return ("### Problem\n" + text.strip() + "\n"
            "\nWrite a complete Python solution using the required function interface. "
            "Include any necessary imports and helper functions. Return only Python code; "
            "do not include examples, explanations, or test calls.\n"
            "### Interface\n" + signature + "\n    ...\n"
            "### Answer\n")


def entity(identifier, text, code, **metadata):
    return {"id": identifier, "text": text, "text_key": normalize(text),
            "code_key": code_key(code), **metadata}


def compare(a, b):
    evidence = []
    if a["text_key"] and a["text_key"] == b["text_key"]:
        evidence.append("normalized_text_exact")
    if a["code_key"] and a["code_key"] == b["code_key"]:
        evidence.append("function_names_normalized_ast_exact")
    x, y = a["text_key"], b["text_key"]
    words_x, words_y = set(x.split()), set(y.split())
    jaccard = len(words_x & words_y) / max(1, len(words_x | words_y))
    ratio = 0.0
    if jaccard >= 0.7:
        ratio = difflib.SequenceMatcher(None, x, y, autojunk=False).ratio()
        if ratio >= 0.9:
            evidence.append("near_text")
    if not evidence:
        return None
    differences = [
        {"target": " ".join(x.split()[i:j]), "other": " ".join(y.split()[k:l])}
        for op, i, j, k, l in difflib.SequenceMatcher(
            None, x.split(), y.split(), autojunk=False).get_opcodes() if op != "equal"
    ]
    return {"pair_id": a["id"] + "|" + b["id"], "target": a["id"],
            "other": b["id"], "evidence": evidence, "text_ratio": round(ratio, 6),
            "target_text": a["text"], "other_text": b["text"],
            "word_differences": differences,
            "binding_sha256": object_hash({"a": a, "b": b})}


def verify_raw(root, manifest_name, repo, revision):
    path = root / f"data/manifests/{manifest_name}.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["repo"] != repo or manifest["revision"] != revision:
        raise ValueError(f"Unexpected source revision: {path}")
    files = []
    for item in manifest["files"]:
        source = root / item["path"]
        if source.stat().st_size != item["bytes"] or sha256(source) != item["sha256"]:
            raise ValueError(f"Source size/SHA256 mismatch: {source}")
        files.append({k: item[k] for k in ("path", "bytes", "sha256")})
    return files


def read_sources(root):
    import pyarrow.parquet as pq

    sources = {
        "mbpp": {"repo": "google-research-datasets/mbpp", "revision": REVISION,
                 "files": verify_raw(root, "mbpp", "google-research-datasets/mbpp", REVISION)},
        "humaneval": {"repo": "openai/openai_humaneval", "revision": HUMANEVAL_REVISION,
                      "files": verify_raw(root, "openai_humaneval", "openai/openai_humaneval", HUMANEVAL_REVISION)},
        "sft": [],
    }
    splits, entities, raw_by_id = {}, {}, {}
    for split, count in SIZES.items():
        path = root / f"data/raw/mbpp/full/{split}-00000-of-00001.parquet"
        rows = pq.read_table(path).to_pylist()
        if len(rows) != count:
            raise ValueError(f"Unexpected MBPP {split} size")
        splits[split] = []
        for index, row in enumerate(rows, 1):
            if (set(row) != {"task_id", "text", "code", "test_list", "test_setup_code", "challenge_test_list"}
                    or type(row["task_id"]) is not int
                    or not all(isinstance(row[k], str) for k in ("text", "code", "test_setup_code"))
                    or not row["text"].strip() or not row["code"].strip()
                    or not all(isinstance(row[k], list) and all(isinstance(t, str) and t.strip() for t in row[k])
                               for k in ("test_list", "challenge_test_list"))):
                raise ValueError(f"Unexpected schema at {split}:{index}")
            identifier = f"mbpp_{split}_{row['task_id']}"
            if identifier in entities:
                raise ValueError("Duplicate MBPP task id within split")
            entities[identifier] = entity(identifier, row["text"], row["code"],
                                           source_file=path.relative_to(root).as_posix(), source_row=index)
            raw_by_id[identifier] = row
            splits[split].append(identifier)
    numeric_ids = [r["task_id"] for r in raw_by_id.values()]
    if len(set(numeric_ids)) != sum(SIZES.values()):
        raise ValueError("MBPP splits share task ids")
    for split, digest in SFT_HASHES.items():
        path = root / f"data/processed/CodeAlpaca-3K/{split}.jsonl"
        if sha256(path) != digest:
            raise ValueError(f"Actual SFT data changed: {path}")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        sources["sft"].append({"path": path.relative_to(root).as_posix(), "rows": len(rows), "sha256": digest,
                                "actual_role": "train" if split == "train" else "checkpoint_selection_validation"})
        for index, row in enumerate(rows, 1):
            identifier = f"sft_{split}_{index}"
            # Match instructions independently of example inputs; conservative by design.
            entities[identifier] = entity(identifier, row["instruction"], row["output"])
    path = root / "data/raw/openai_humaneval/openai_humaneval/test-00000-of-00001.parquet"
    for row in pq.read_table(path).to_pylist():
        code = row["prompt"] + row["canonical_solution"]
        tree = ast.parse(code)
        description = "\n".join(ast.get_docstring(n) or "" for n in tree.body if isinstance(n, ast.FunctionDef))
        entities[row["task_id"]] = entity(row["task_id"], description, code)
    return splits, entities, raw_by_id, sources


def overlap_pairs(splits, entities):
    common = [key for key in entities if key.startswith(("sft_", "HumanEval/"))]
    for split in ("train", "validation"):
        reserved = splits["test"] + splits["prompt"] + common
        if split == "train":
            reserved = splits["validation"] + reserved
        for index, identifier in enumerate(splits[split]):
            # Earlier original rows have priority for within-split duplicates.
            others = reserved + splits[split][:index]
            for other in others:
                pair = compare(entities[identifier], entities[other])
                if pair:
                    yield pair


def decision_for(pair, reviews):
    if any(e.endswith("_exact") for e in pair["evidence"]):
        return "exclude_exact_overlap", "Conservative exact text/structural overlap policy"
    review = reviews.get(pair["pair_id"])
    if review is None:
        return "quarantine_unreviewed_near_match", "Near text requires explicit review"
    if review["binding_sha256"] != pair["binding_sha256"]:
        raise ValueError(f"Stale overlap review: {pair['pair_id']}")
    if review["decision"] not in ("distinct_task", "exclude_overlap", "quarantine") or not review["reason"].strip():
        raise ValueError(f"Invalid overlap review: {pair['pair_id']}")
    return review["decision"], review["reason"]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(path)


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    with tmp.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def prepare(root=ROOT, output_dir=None, review_path=None, tokenizer_json=None, max_prompt_tokens=512):
    root = Path(root)
    destination = Path(output_dir) if output_dir else root / "data/processed/MBPP-GRPO"
    review_path = Path(review_path) if review_path else root / "configs/mbpp_grpo_overlap_review.json"
    reviews = json.loads(review_path.read_text(encoding="utf-8")) if review_path.exists() else {}
    tokenizer = None
    tokenizer_info = {"status": "not_run"}
    if tokenizer_json is not None:
        from tokenizers import Tokenizer
        tokenizer_json = Path(tokenizer_json)
        tokenizer = Tokenizer.from_file(str(tokenizer_json))
        tokenizer_info = {
            "status": "checked", "tokenizer_json_sha256": sha256(tokenizer_json),
            "tokenizers_version": version("tokenizers"), "add_special_tokens": False,
            "chat_template_applied": False, "max_prompt_tokens": max_prompt_tokens,
            "overlength_policy": "exclude without truncating; preserve original in exclusions",
        }
    splits, entities, raw, sources = read_sources(root)
    blocked, audit = {}, []
    for pair in overlap_pairs(splits, entities):
        action, reason = decision_for(pair, reviews)
        pair.update(action=action, reason=reason)
        audit.append(pair)
        if action != "distinct_task":
            blocked.setdefault(pair["target"], []).append({"reason": action, "other": pair["other"]})
    audit_ids = {p["pair_id"] for p in audit}
    if reviews.keys() - audit_ids:
        raise ValueError("Review file contains unknown/stale pair ids")
    selected = {"train": [], "validation": []}
    lengths = {"train": [], "validation": []}
    exclusions = []
    for split in selected:
        for identifier in splits[split]:
            row, origin = raw[identifier], entities[identifier]
            interface, reasons = inspect_task(row)
            prompt = prompt_for(row["text"], interface["signature"]) if interface else None
            tokens = len(tokenizer.encode(prompt, add_special_tokens=False).ids) if tokenizer and prompt else None
            if tokens is not None:
                lengths[split].append(tokens)
                if tokens > max_prompt_tokens:
                    reasons.append("prompt_exceeds_token_limit")
            issues = [{"reason": r} for r in reasons] + blocked.get(identifier, [])
            if issues:
                exclusions.append({"task_id": identifier, "source_split": split,
                                   "reasons": issues, "source_row": origin["source_row"],
                                   "source_record": row})
                continue
            selected[split].append({
                "task_id": identifier, "source_task_id": row["task_id"],
                "source": "google-research-datasets/mbpp", "source_config": "full",
                "source_revision": REVISION, "split": split,
                "source_file": origin["source_file"], "source_row": origin["source_row"],
                "source_record_sha256": object_hash(row), "text": row["text"],
                "prompt_version": PROMPT_VERSION,
                "prompt": prompt, "prompt_tokens": tokens, **interface,
                "tests": row["test_list"], "test_setup_code": row["test_setup_code"],
                "challenge_tests": row["challenge_test_list"], "reference_code": row["code"],
                "reference_validation": "not_run", "ready_for_training": False,
            })
    for split, records in selected.items():
        path = destination / f"{split}.jsonl"
        write_jsonl(path, records)
        if [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] != records:
            raise AssertionError("Export reread mismatch")
    write_jsonl(destination / "exclusions.jsonl", exclusions)
    write_jsonl(root / "data/reports/mbpp_grpo_overlap_audit.jsonl", audit)
    artifacts = [{"path": p.relative_to(root).as_posix() if p.is_relative_to(root) else str(p),
                  "rows": len(records), "bytes": p.stat().st_size, "sha256": sha256(p)}
                 for p, records in [(destination / f"{split}.jsonl", records) for split, records in selected.items()]
                 + [(destination / "exclusions.jsonl", exclusions),
                    (root / "data/reports/mbpp_grpo_overlap_audit.jsonl", audit)]]
    manifest = {
        "policy_version": POLICY_VERSION, "prompt_version": PROMPT_VERSION,
        "builder": {"path": "scripts/prepare_mbpp_grpo.py", "sha256": sha256(Path(__file__))},
        "dependencies": {"pyarrow": version("pyarrow")},
        "review": {"path": review_path.relative_to(root).as_posix() if review_path.is_relative_to(root) else str(review_path),
                   "sha256": sha256(review_path) if review_path.exists() else None},
        "sources": sources, "license": "CC-BY-4.0", "upstream_card": "data/raw/mbpp/README.md",
        "source_counts": SIZES, "prepared_counts": {s: len(r) for s, r in selected.items()},
        "prepared_tests": {s: sum(len(r["tests"]) for r in records) for s, records in selected.items()},
        "excluded_counts": dict(Counter(r["source_split"] for r in exclusions)),
        "exclusion_reason_counts": dict(Counter(reason["reason"] for r in exclusions for reason in r["reasons"])),
        "overlap_action_counts": dict(Counter(r["action"] for r in audit)),
        "artifacts": artifacts,
        "protocol": {"train_split": "original full train only; source order; no reshuffle or resplit",
                     "validation_split": "original full validation only",
                     "reserved": "full test 500 and HumanEval 164: audit only; no training export; prompt 10 never trained",
                     "prompt_fields": ["text", "function interface derived statically from reference/test names"],
                     "reward_tests": "original test_list only; every test retained verbatim; challenge tests stored separately",
                     "near_match_rule": "normalized word-set Jaccard >=0.7 AND character SequenceMatcher >=0.9",
                     "overlap_policy": "exact normalized text or function-name-normalized AST: exclude target; near text: explicit bound review or quarantine",
                     "within_split_priority": "earlier original row retained; conservative duplicate chains can exclude extra rows"},
        "validation": {"raw_hashes_checked": True, "export_reread_checked": True,
                       "dataset_code_executed": False, "reference_sandbox_validation": "not_run",
                       "tokenizer_length_validation": tokenizer_info, "ready_for_training": False},
        "prompt_lengths_before_exclusions": {
            split: {"count": len(values), "max": max(values, default=None),
                    "over_limit": sum(v > max_prompt_tokens for v in values)}
            for split, values in lengths.items()},
        "limitations": [
            "Static preparation is not reference correctness certification. Require isolated reference validation before training.",
            "No default tokenizer truncation: filter/report prompt lengths with the actual RL tokenizer before rollout.",
            "Near-text and structural heuristics do not establish absence of semantic or pretraining contamination.",
            "SFT comparison covers the actual 3K training and checkpoint-selection data, not the unused KodCode corpus.",
            "Custom class tasks require an explicit input/type adapter; original records are preserved in exclusions.",
            "Do not pass whole records to a chat template: generation consumes prompt only; tests/reference remain judge-side metadata.",
            "Final test protocol and reference validation remain to be implemented; no test outcomes were used for selection.",
        ],
    }
    write_json(root / "data/manifests/mbpp_grpo.prepared.json", manifest)
    print(json.dumps({"prepared": manifest["prepared_counts"], "excluded": manifest["excluded_counts"],
                      "overlap_actions": manifest["overlap_action_counts"], "ready_for_training": False}, ensure_ascii=False))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--review", type=Path)
    parser.add_argument("--tokenizer-json", type=Path, help="Saved SFT tokenizer.json; optional offline length check")
    parser.add_argument("--max-prompt-tokens", type=int, default=512)
    args = parser.parse_args()
    if args.max_prompt_tokens < 1:
        parser.error("--max-prompt-tokens must be positive")
    prepare(output_dir=args.output_dir, review_path=args.review,
            tokenizer_json=args.tokenizer_json, max_prompt_tokens=args.max_prompt_tokens)


if __name__ == "__main__":
    main()
