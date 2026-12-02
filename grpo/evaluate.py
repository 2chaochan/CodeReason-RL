"""Greedy Pass@1 on the fixed verified validation subset. No test-set access."""
import argparse
from pathlib import Path
import time

from grpo.common import (append_json, base_identity, check_lengths, environment, evaluation_mode, fresh_directory,
                         load_config, load_data, load_model, merged_identity, resolve_adapter, write_json)
from grpo.backend import create_backend, options
from codereason.rewards.execution import rewards


def evaluate_model(model, tokenizer, rows, backend, output, max_new_tokens=512):
    import torch
    output = fresh_directory(output)
    started = time.monotonic()
    generated = []
    with evaluation_mode(model), torch.inference_mode():
        for row in rows:
            inputs = tokenizer(row["prompt"], add_special_tokens=False, return_tensors="pt").to(model.device)
            ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                 use_cache=True, pad_token_id=tokenizer.pad_token_id,
                                 eos_token_id=tokenizer.eos_token_id)[0, inputs.input_ids.shape[1]:].tolist()
            generated.append((tokenizer.decode(ids, skip_special_tokens=True), row, ids))
    results = backend.batch([(text, row) for text, row, _ in generated])
    for (text, row, ids), result in zip(generated, results):
        if row["task_id"] != result["task_id"]:
            raise ValueError("evaluation task alignment")
        append_json(output / "predictions.jsonl", {"task_id": row["task_id"], "completion": text,
                    "generated_tokens": len(ids), "truncated": not ids or ids[-1] != tokenizer.eos_token_id,
                    "judgement": result, "rewards": rewards(result)})
    passed = sum(r["status"] == "pass" for r in results)
    metrics = {"rows": len(rows), "passed": passed, "pass_at_1": passed/len(rows),
               "protocol": "one greedy completion per verified MBPP validation task",
               "wall_seconds": time.monotonic()-started}
    write_json(output / "metrics.json", metrics)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--adapter", type=Path, help="RL adapter on this exact merged SFT model")
    parser.add_argument("--base-model", action="store_true", help="Evaluate pinned raw Base instead of a certified SFT merge")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=Path(__file__).parent / "configs/default.json")
    parser.add_argument("--limit", type=int, help="Debug subset, not a full baseline")
    options(parser)
    args = parser.parse_args()
    env = environment()
    cfg = load_config(args.config)
    if args.base_model and args.adapter:
        parser.error("RL adapters must use the certified SFT merge, not raw Base")
    identity = base_identity(args.model) if args.base_model else merged_identity(args.model)
    rows, data = load_data(args.data_version)
    rows = rows["validation"]
    if args.limit is not None:
        if args.limit < 1:
            parser.error("limit must be positive")
        rows = rows[:args.limit]
    if args.adapter:
        # Prevent pairing an adapter with a different merged SFT model.
        from grpo.common import read_json, digest
        args.adapter, run_root = resolve_adapter(args.adapter)
        run = read_json(run_root / "run.json")
        if run["identity"]["model"]["manifest_sha256"] != digest(args.model / "merge_manifest.json"):
            raise ValueError("RL adapter belongs to another SFT initialization")
    backend = create_backend(args)
    model, tokenizer = load_model(args.model, cfg["dtype"], args.adapter, require_merge=False)
    lengths = check_lengths(rows, tokenizer, cfg["max_prompt_tokens"])
    metrics = evaluate_model(model, tokenizer, rows, backend, args.output, cfg["max_completion_length"])
    write_json(args.output / "run.json", {"environment": env, "model": identity, "data": data,
               "judge": backend.identity, "config": cfg, "lengths": lengths, "debug_subset": args.limit is not None,
               "adapter": str(args.adapter) if args.adapter else None})
    print(metrics)


if __name__ == "__main__":
    main()
