"""Compare a quantized base and SFT adapter on the SFT validation set.

Diagnostic loss and syntax only: never executes candidates or claims Pass@1.
"""
import argparse
import ast
from contextlib import nullcontext
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import re
import time

from data_utils import PROMPT_VERSION, encode_rows, prompt_for, read_data


def extract_code(text):
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, flags=re.S)
    if "```" in text:
        return blocks[0].strip() if len(blocks) == 1 else ""
    return text.strip()


def syntax_valid(text):
    code = extract_code(text)
    if not code:
        return False
    try:
        tree = ast.parse(code)
        return bool(tree.body)
    except (SyntaxError, ValueError, RecursionError):
        return False


def summarize(rows):
    if not rows or sum(row["target_tokens"] for row in rows) == 0:
        raise ValueError("No evaluated tokens")
    if any(not math.isfinite(row["loss"]) for row in rows):
        raise ValueError("Nonfinite validation loss")
    generated = [row for row in rows if "completion" in row]
    return {"validation_rows": len(rows),
            "mean_sample_completion_loss": sum(row["loss"] for row in rows) / len(rows),
            "token_weighted_completion_loss": sum(row["loss"] * row["target_tokens"] for row in rows)
                / sum(row["target_tokens"] for row in rows),
            "generation_rows": len(generated),
            "syntax_valid_rate": sum(row["syntax_valid"] for row in generated) / len(generated) if generated else None,
            "generation_length_limit_rate": sum(row["length_limit_reached"] for row in generated) / len(generated) if generated else None}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="config.4090.json")
    p.add_argument("--adapter", default="/root/autodl-tmp/outputs/sft4090/adapter")
    p.add_argument("--output-dir", default="/root/autodl-tmp/outputs/sft4090-comparison")
    p.add_argument("--generation-limit", type=int, default=20, help="First N validation rows; 0 skips generation")
    p.add_argument("--max-new-tokens", type=int, default=512)
    args = p.parse_args()
    if args.generation_limit < 0 or args.max_new_tokens <= 0:
        p.error("Invalid generation lengths")
    cfg_path = Path(args.config).resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    model_path = (cfg_path.parent / cfg["model_path"]).resolve()
    validation = (cfg_path.parent / cfg["validation_path"]).resolve()
    adapter = Path(args.adapter).resolve()
    out = Path(args.output_dir).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {out}; use a new --output-dir")
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
    from peft import PeftModel
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Requires one visible CUDA GPU")
    manifest = json.loads((model_path / "download_manifest.json").read_text(encoding="utf-8"))
    run = json.loads((adapter.parent / "run.json").read_text(encoding="utf-8"))
    if run["model"] != manifest or run["prompt_version"] != PROMPT_VERSION:
        raise ValueError("Base revision or prompt differs from training")
    if run.get("smoke"):
        raise ValueError("Use a formal-training adapter, not the smoke adapter")
    rows, data_info = read_data(validation, "validation")
    if run["data"]["validation"]["sha256"] != data_info["sha256"]:
        raise ValueError("Validation data differs from training run")
    tokenizer = AutoTokenizer.from_pretrained(adapter, local_files_only=True, trust_remote_code=False)
    base_tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    if tokenizer.get_vocab() != base_tokenizer.get_vocab() or tokenizer.eos_token_id != base_tokenizer.eos_token_id:
        raise ValueError("Adapter and base tokenizer differ")
    encoded, lengths = encode_rows(rows, tokenizer, cfg["max_length"])
    if lengths["excluded"]:
        raise ValueError("Validation overlength rows found; review before comparison")
    set_seed(cfg["seed"])
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    base = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, trust_remote_code=False,
        quantization_config=quant, device_map={"": 0}, torch_dtype=torch.float16, attn_implementation="sdpa")
    # Match k-bit training's fp32 nonquantized parameters for both policies.
    from peft import prepare_model_for_kbit_training
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=False)
    model = PeftModel.from_pretrained(base, adapter, local_files_only=True).eval()
    model.config.use_cache = True
    out.mkdir(parents=True, exist_ok=True)
    metadata = {"model": manifest, "adapter": str(adapter), "training_fingerprint": run["fingerprint"],
        "data": data_info, "prompt_version": PROMPT_VERSION,
        "generation": {"limit": args.generation_limit, "max_new_tokens": args.max_new_tokens, "do_sample": False},
        "precision": "NF4 double quant; fp16 compute; same loaded base with RL-free SFT adapter enabled/disabled",
        "packages": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "peft", "bitsandbytes")},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "scope": "SFT validation diagnostics; checkpoint selection used these rows; not independent Pass@1"}
    (out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    summary = {}
    for policy in ("base", "sft"):
        set_seed(cfg["seed"])
        started = time.monotonic()
        results = []
        context = model.disable_adapter() if policy == "base" else nullcontext()
        with context, torch.inference_mode(), (out / f"{policy}.jsonl").open("w", encoding="utf-8") as stream:
            for i, example in enumerate(encoded):
                batch = {key: torch.tensor([value], device="cuda:0") for key, value in example.items()}
                with torch.autocast("cuda", dtype=torch.float16):
                    loss_output = model(**batch, use_cache=False)
                    loss = loss_output.loss.item()
                del loss_output
                record = {"validation_line": i + 1, "loss": loss,
                          "target_tokens": sum(v != -100 for v in example["labels"][1:])}
                if i < args.generation_limit:
                    prompt = tokenizer(prompt_for(rows[i]), add_special_tokens=False, return_tensors="pt").to("cuda:0")
                    with torch.autocast("cuda", dtype=torch.float16):
                        output = model.generate(**prompt, max_new_tokens=args.max_new_tokens, do_sample=False,
                            use_cache=True, pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
                    tokens = output[0, prompt.input_ids.shape[1]:].tolist()
                    completion = tokenizer.decode(tokens, skip_special_tokens=True)
                    record.update(completion=completion, syntax_valid=syntax_valid(completion),
                        generated_tokens=len(tokens), length_limit_reached=len(tokens) >= args.max_new_tokens
                        and tokens[-1] != tokenizer.eos_token_id)
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
                results.append(record)
                print(f"{policy}: {i+1}/{len(encoded)}, loss={loss:.4f}", flush=True)
        summary[policy] = {**summarize(results), "wall_seconds": time.monotonic() - started}
    summary["sft_minus_base_token_loss"] = summary["sft"]["token_weighted_completion_loss"] - summary["base"]["token_weighted_completion_loss"]
    summary["interpretation"] = "Lower loss means better fit to these reference answers. Syntax rate is not functional correctness. No code executed."
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
