"""Frozen validation diagnostic: greedy plus N sampled candidates, never training.

Task-level seeds and atomic generation caches make recovery independent of how
many tasks were already judged. Deferred mode permits judging via an existing
authenticated Jupyter/SSH connection without exposing a new network port.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import time

from grpo.common import (ROOT, check_lengths, digest, environment, evaluation_mode,
                         fingerprint, load_config, load_data, load_model, merged_identity,
                         read_json, resolve_adapter, source_hashes, write_json)
from grpo.backend import create_backend, options
from codereason.rewards.execution import rewards

PROTOCOL = "validation-sampling-diagnostic-v1"


def task_seed(seed, task_id):
    return int(fingerprint({"seed": seed, "task_id": task_id})[:8], 16) % (2**31)


def task_paths(output, task_id):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", task_id):
        raise ValueError("Unsafe task identifier")
    out = Path(output)
    return out/"generations"/(task_id+".json"), out/"judgements"/(task_id+".json")


def check_generation(item, row, binding, samples, seed):
    if (item["binding"] != binding or item["record_sha256"] != fingerprint(row)
            or item["task_id"] != row["task_id"] or item["task_seed"] != task_seed(seed, row["task_id"])):
        raise ValueError("Stale/misaligned generation cache")
    cs = item["candidates"]
    if (len(cs) != samples+1 or cs[0]["kind"] != "greedy"
            or [c["sample_index"] for c in cs] != [None, *range(samples)]
            or any(c["kind"] != "sampled" for c in cs[1:])
            or any(not isinstance(c["completion"], str) or type(c["generated_tokens"]) is not int for c in cs)):
        raise ValueError("Incomplete/corrupt candidate cache")
    if item["candidates_sha256"] != fingerprint(cs):
        raise ValueError("Candidate cache content hash differs")
    return item


def make_judgement(generation, row, results):
    if (len(results) != len(generation["candidates"])
            or any(r["task_id"] != row["task_id"] or r["tests_sha256"] != fingerprint(row["tests"])
                   or r["total_tests"] != len(row["tests"]) for r in results)):
        raise ValueError("Judge result task/test alignment mismatch")
    # Validate fatal states and test-count consistency using the frozen policy.
    for result in results:
        rewards(result)
    return {"binding": generation["binding"], "task_id": row["task_id"],
            "generation_sha256": fingerprint(generation), "results": results,
            "results_sha256": fingerprint(results)}


def check_judgement(judged, generation, row):
    expected = make_judgement(generation, row, judged["results"])
    if judged != expected:
        raise ValueError("Stale/misaligned judgement cache")
    return judged


def evaluate_task(row, output, binding, samples, seed, generate, backend=None):
    gp, jp = task_paths(output, row["task_id"])
    if gp.exists():
        generation = check_generation(read_json(gp), row, binding, samples, seed)
    else:
        candidates = generate(row, task_seed(seed, row["task_id"]))
        generation = {"binding": binding, "task_id": row["task_id"], "record_sha256": fingerprint(row),
                      "task_seed": task_seed(seed, row["task_id"]), "candidates": candidates,
                      "candidates_sha256": fingerprint(candidates)}
        check_generation(generation, row, binding, samples, seed)
        write_json(gp, generation)  # Before judging: infrastructure failure cannot trigger fresh sampling.
    if jp.exists():
        check_judgement(read_json(jp), generation, row)
    elif backend is not None:
        results = backend.batch([(c["completion"], row) for c in generation["candidates"]])
        write_json(jp, make_judgement(generation, row, results))
    return generation


def summarize(output):
    out = Path(output)
    run = read_json(out/"run.json")
    identity, binding = run["identity"], run["fingerprint"]
    if fingerprint(identity) != binding or len(set(identity["task_ids"])) != len(identity["task_ids"]):
        raise ValueError("Run identity corrupted or task identifiers duplicated")
    splits, data = load_data(identity["data_version"])
    if data != identity["data"]:
        raise ValueError("Dataset changed after this experiment was frozen")
    lookup = {r["task_id"]: r for r in splits["validation"]}
    rows = [lookup[t] for t in identity["task_ids"]]
    samples = identity["sampling"]["samples"]
    task_results, generated, sampled_passes = [], 0, 0
    statuses = Counter()
    for row in rows:
        gp, jp = task_paths(out, row["task_id"])
        if not gp.exists():
            continue
        g = check_generation(read_json(gp), row, binding, samples, identity["sampling"]["seed"])
        generated += 1
        if not jp.exists():
            continue
        j = check_judgement(read_json(jp), g, row)
        count = sum(r["status"] == "pass" for r in j["results"][1:])
        sampled_passes += count
        statuses.update(r["status"] for r in j["results"])
        task_results.append({"task_id": row["task_id"], "greedy_pass": j["results"][0]["status"] == "pass",
                             "sample_pass_count": count, "sample_count": samples,
                             "sample_success_fraction": count/samples, "any_sample_pass": count > 0,
                             "truncated_samples": sum(c["truncated"] for c in g["candidates"][1:])})
    n = len(task_results)
    result = {"protocol": PROTOCOL, "complete": n == len(rows), "debug_subset": identity["debug_subset"],
              "expected_tasks": len(rows), "generated_tasks": generated, "judged_tasks": n,
              "greedy_passed": sum(r["greedy_pass"] for r in task_results),
              "greedy_pass_at_1": sum(r["greedy_pass"] for r in task_results)/n if n else None,
              "sampled_candidates": n*samples, "sampled_passed": sampled_passes,
              "sampled_candidate_accuracy": sampled_passes/(n*samples) if n else None,
              "tasks_with_any_sample_pass": sum(r["any_sample_pass"] for r in task_results),
              "empirical_any_success_at_n": sum(r["any_sample_pass"] for r in task_results)/n if n else None,
              "candidate_statuses": dict(statuses), "tasks": task_results,
              "interpretation": "Greedy is the primary score. N-draw success is diagnostic, not a deployment score; zero/N does not prove inability. No selection of sampled answers for greedy scoring."}
    write_json(out/"metrics.json", result)
    return result


def compare(sft, rl, output):
    a, b = [read_json(Path(p)/"run.json") for p in (sft, rl)]
    shared_a = {k:v for k,v in a["identity"].items() if k != "adapter"}
    shared_b = {k:v for k,v in b["identity"].items() if k != "adapter"}
    if shared_a != shared_b or a["identity"]["adapter"] is not None or b["identity"]["adapter"] is None:
        raise ValueError("Models differ beyond the RL adapter or are not SFT vs RL")
    ma, mb = summarize(sft), summarize(rl)
    if not ma["complete"] or not mb["complete"]:
        raise ValueError("Cannot compare incomplete diagnostics")
    left, right = [{r["task_id"]:r for r in m["tasks"]} for m in (ma,mb)]
    paired = [{"task_id":t, "sft":left[t], "rl":right[t],
               "sample_pass_count_delta": right[t]["sample_pass_count"]-left[t]["sample_pass_count"]}
              for t in a["identity"]["task_ids"]]
    result = {"protocol": PROTOCOL, "complete": True, "data": a["identity"]["data"],
              "sampling": a["identity"]["sampling"],
              "sft": {k:v for k,v in ma.items() if k != "tasks"},
              "rl": {k:v for k,v in mb.items() if k != "tasks"}, "paired_tasks": paired,
              "scope": "Frozen validation only. Descriptive single-seed diagnostic; do not recycle validation solutions into training."}
    write_json(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=ROOT/"grpo/configs/default.json")
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--deferred-judge", type=Path, help="Frozen local-Docker judge identity for Jupyter relay")
    options(parser)
    args = parser.parse_args()
    if args.samples < 1 or args.samples > 32 or args.seed < 0 or (args.limit is not None and not 1 <= args.limit <= 87):
        parser.error("Invalid sample count, seed or validation subset")
    env = environment()
    cfg = load_config(args.config)
    splits, data = load_data(args.data_version)
    rows = splits["validation"][:args.limit] if args.limit else splits["validation"]
    model_info = merged_identity(args.model)
    adapter_identity = None
    if args.adapter:
        args.adapter, root = resolve_adapter(args.adapter)
        origin = read_json(root/"run.json")
        if (origin["identity"]["model"] != model_info
                or origin["identity"]["data"]["split_hashes"]["validation"] != data["split_hashes"]["validation"]):
            raise ValueError("RL adapter initialization/validation differs")
        adapter_identity = {"weights_sha256": digest(args.adapter/"adapter_model.safetensors"),
                            "config_sha256": digest(args.adapter/"adapter_config.json"),
                            "origin_run_fingerprint": origin["fingerprint"]}
    if args.deferred_judge:
        judge = read_json(args.deferred_judge)
        if judge["code"] != source_hashes() or judge["data"] != data or judge["kind"] != "jupyter-relay-local-docker":
            raise ValueError("Relay code/data/identity mismatch")
        backend = None
    else:
        backend = create_backend(args)
        judge = backend.identity
    identity = {"protocol": PROTOCOL, "model": model_info, "adapter": adapter_identity,
                "data_version": args.data_version, "data": data,
                "task_ids": [r["task_id"] for r in rows], "debug_subset": args.limit is not None,
                "sampling": {"samples": args.samples, "seed": args.seed,
                             "task_seed_rule": "sha256(seed,task_id) first32bits modulo 2**31",
                             "temperature": cfg["temperature"], "top_p": cfg["top_p"], "top_k": 0,
                             "max_completion_length": cfg["max_completion_length"], "dtype": cfg["dtype"],
                             "batching": "one greedy then one N-return-sequences sampled batch per task"},
                "judge": judge, "code": source_hashes(), "packages": env["packages"], "gpu": env["gpu"]}
    binding = fingerprint(identity)
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        if not args.resume or read_json(out/"run.json")["fingerprint"] != binding:
            raise ValueError("Existing run requires --resume with identical frozen identity")
    else:
        if args.resume:
            raise ValueError("No existing run to resume")
        write_json(out/"run.json", {"identity": identity, "fingerprint": binding, "environment": env})
        for name in source_hashes():
            target = out/"source"/name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((ROOT/name).read_bytes())
    (out/"judgements").mkdir(exist_ok=True)
    # A complete cached run can be finalized without reloading any model.
    pending = []
    for row in rows:
        gp, _ = task_paths(out, row["task_id"])
        if gp.exists():
            check_generation(read_json(gp), row, binding, args.samples, args.seed)
        else:
            pending.append(row)
    if pending:
        import torch
        from transformers import GenerationConfig, set_seed
        model, tokenizer = load_model(args.model, cfg["dtype"], args.adapter, require_merge=False)
        write_json(out/"lengths.json", check_lengths(rows, tokenizer, cfg["max_prompt_tokens"]))

        def generate(row, seed):
            inputs = tokenizer(row["prompt"], add_special_tokens=False, return_tensors="pt").to(model.device)
            result = []
            with evaluation_mode(model), torch.inference_mode():
                for kind, count in (("greedy", 1), ("sampled", args.samples)):
                    set_seed(seed)
                    params = dict(max_new_tokens=cfg["max_completion_length"], use_cache=True,
                                  pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                                  do_sample=kind == "sampled", num_return_sequences=count, top_k=0,
                                  repetition_penalty=1.0)
                    if kind == "sampled":
                        params.update(temperature=cfg["temperature"], top_p=cfg["top_p"])
                    generated = model.generate(**inputs, generation_config=GenerationConfig(**params))
                    for i, ids in enumerate(generated[:, inputs.input_ids.shape[1]:].tolist()):
                        # Batched generation pads short sequences with EOS. Count through the first EOS.
                        if tokenizer.eos_token_id in ids:
                            ids = ids[:ids.index(tokenizer.eos_token_id)+1]
                        result.append({"kind": kind, "sample_index": i if kind == "sampled" else None,
                                       "completion": tokenizer.decode(ids, skip_special_tokens=True),
                                       "generated_tokens": len(ids),
                                       "truncated": not ids or ids[-1] != tokenizer.eos_token_id})
            return result
    else:
        def generate(row, seed):
            raise AssertionError("Unexpected regeneration of cached candidates")
    start = time.monotonic()
    for i, row in enumerate(rows, 1):
        evaluate_task(row, out, binding, args.samples, args.seed, generate, backend)
        metrics = summarize(out)
        print(json.dumps({"generated": metrics["generated_tasks"], "judged": metrics["judged_tasks"],
                          "tasks": len(rows), "seconds": round(time.monotonic()-start, 1)}), flush=True)
    write_json(out/"generation-finished.json", {"finished": True, "tasks": len(rows)})
    print(json.dumps({k:v for k,v in summarize(out).items() if k != "tasks"}), flush=True)


if __name__ == "__main__":
    main()
