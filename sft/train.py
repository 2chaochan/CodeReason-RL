"""Single-GPU T4 QLoRA SFT. Run preflight, then smoke, then full training."""
import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import subprocess
import time

from data_utils import CompletionCollator, PROMPT_VERSION, encode_rows, read_data


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--model-path")
    parser.add_argument("--output-dir")
    parser.add_argument("--preflight", action="store_true", help="Check GPU/data/tokenization without loading weights")
    parser.add_argument("--smoke", action="store_true", help="3 optimizer steps on up to 64 rows, separate output")
    parser.add_argument("--allow-length-filter", action="store_true", help="Explicitly accept reported overlength exclusions")
    parser.add_argument("--resume-from-checkpoint")
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    expected_keys = {"model_path", "train_path", "validation_path", "output_dir", "max_length", "epochs",
                     "learning_rate", "batch_size", "gradient_accumulation_steps", "lora_r", "lora_alpha",
                     "lora_dropout", "seed", "eval_steps", "save_steps"}
    if set(cfg) != expected_keys:
        raise ValueError(f"Unexpected/missing config keys: {set(cfg) ^ expected_keys}")
    for key in ("model_path", "train_path", "validation_path", "output_dir"):
        cfg[key] = str((config_path.parent / cfg[key]).resolve())
    if args.model_path:
        cfg["model_path"] = str(Path(args.model_path).resolve())
    if args.output_dir:
        cfg["output_dir"] = str(Path(args.output_dir).resolve())
    if args.smoke:
        cfg["output_dir"] += "-smoke"
    for key in ("max_length", "epochs", "learning_rate", "batch_size", "gradient_accumulation_steps",
                "lora_r", "lora_alpha", "eval_steps", "save_steps"):
        if not isinstance(cfg[key], (int, float)) or not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"Invalid {key}")
    for key in ("max_length", "batch_size", "gradient_accumulation_steps", "lora_r", "lora_alpha", "eval_steps", "save_steps", "seed"):
        if type(cfg[key]) is not int:
            raise ValueError(f"{key} must be an integer")
    if not 0 <= cfg["lora_dropout"] < 1 or cfg["save_steps"] % cfg["eval_steps"]:
        raise ValueError("Invalid dropout or save_steps must be divisible by eval_steps")
    import torch
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                              Trainer, TrainerCallback, TrainingArguments, set_seed)
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Requires exactly one visible CUDA GPU; set CUDA_VISIBLE_DEVICES=0")
    set_seed(cfg["seed"])
    model_path = Path(cfg["model_path"])
    model_manifest = json.loads((model_path / "download_manifest.json").read_text(encoding="utf-8"))
    if model_manifest.get("repo") != "Qwen/Qwen3-4B-Base" or len(model_manifest.get("revision", "")) != 40:
        raise ValueError("Use download_model.py to prepare a pinned Qwen3-4B-Base snapshot")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    datasets, data_metadata, length_report = {}, {}, {}
    for split, key in (("train", "train_path"), ("validation", "validation_path")):
        rows, data_metadata[split] = read_data(cfg[key], split)
        datasets[split], length_report[split] = encode_rows(rows, tokenizer, cfg["max_length"])
    report_path = config_path.parent / ("length-report-smoke.json" if args.smoke else "length-report.json")
    write_json(report_path, length_report)
    print(json.dumps(length_report, ensure_ascii=False, indent=2))
    if any(not rows for rows in datasets.values()):
        raise ValueError("Empty retained split")
    env = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
           "gpu": torch.cuda.get_device_name(0), "gpu_bytes": torch.cuda.get_device_properties(0).total_memory,
           "packages": {p: importlib.metadata.version(p) for p in
                        ("transformers", "peft", "accelerate", "bitsandbytes", "huggingface-hub", "safetensors")}}
    print(json.dumps(env, indent=2))
    if args.preflight:
        print(f"Preflight completed. Review {report_path}; weights and backward pass have NOT been tested.")
        return
    if any(item["excluded"] for item in length_report.values()) and not args.allow_length_filter:
        raise ValueError("Overlength samples found. Review length-report.json; increase max_length or explicitly --allow-length-filter")
    out = Path(cfg["output_dir"])
    identity = {"config": cfg, "data": data_metadata, "model": model_manifest,
                "prompt_version": PROMPT_VERSION, "smoke": args.smoke,
                "allow_length_filter": args.allow_length_filter,
                "code_sha256": {name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                                for name in ("train.py", "data_utils.py")}}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    if args.resume_from_checkpoint:
        checkpoint = Path(args.resume_from_checkpoint).resolve()
        previous = json.loads((out / "run.json").read_text(encoding="utf-8"))
        if previous["fingerprint"] != fingerprint or checkpoint.parent != out or not (checkpoint / "trainer_state.json").exists():
            raise ValueError("Resume requires matching run/config/code/data and a checkpoint directly within output_dir")
    elif out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {out}; use a new output_dir or resume")
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "run.json", {**identity, "fingerprint": fingerprint, "environment": env})
    write_json(out / "length-report.json", length_report)
    (out / "requirements.actual.txt").write_text(subprocess.check_output(
        [__import__("sys").executable, "-m", "pip", "freeze"], text=True), encoding="utf-8")
    for name in ("train.py", "data_utils.py", "config.json"):
        source = config_path if name == "config.json" else Path(__file__).parent / name
        (out / ("source-" + name)).write_bytes(source.read_bytes())
    if args.smoke:
        datasets = {key: value[:64 if key == "train" else 16] for key, value in datasets.items()}
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, trust_remote_code=False,
                quantization_config=quant, device_map={"": 0}, torch_dtype=torch.float16, attn_implementation="sdpa")
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                            gradient_checkpointing_kwargs={"use_reentrant": False})
    targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    names = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
    if not set(targets) <= names:
        raise ValueError("Missing expected LoRA target modules")
    model = get_peft_model(model, LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"],
                lora_dropout=cfg["lora_dropout"], target_modules=targets, bias="none", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    tracked = {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}

    class CheckFinite(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            for key, value in (logs or {}).items():
                if isinstance(value, (int, float)) and not math.isfinite(value):
                    raise RuntimeError(f"Nonfinite training metric: {key}={value}")

    steps = 3 if args.smoke else cfg["eval_steps"]
    training_args = TrainingArguments(output_dir=str(out), num_train_epochs=cfg["epochs"],
        max_steps=3 if args.smoke else -1, per_device_train_batch_size=cfg["batch_size"],
        per_device_eval_batch_size=1, gradient_accumulation_steps=1 if args.smoke else cfg["gradient_accumulation_steps"],
        learning_rate=cfg["learning_rate"], lr_scheduler_type="cosine", warmup_ratio=0.03,
        fp16=True, bf16=False, tf32=False, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, optim="adamw_torch",
        logging_steps=1 if args.smoke else 10, logging_first_step=True, logging_nan_inf_filter=False,
        eval_strategy="steps", eval_steps=steps, save_strategy="steps",
        save_steps=3 if args.smoke else cfg["save_steps"], save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        prediction_loss_only=True, label_names=["labels"], report_to="none", seed=cfg["seed"], data_seed=cfg["seed"],
        remove_unused_columns=False, dataloader_num_workers=0, save_safetensors=True)
    trainer = Trainer(model=model, args=training_args, train_dataset=datasets["train"],
        eval_dataset=datasets["validation"], processing_class=tokenizer,
        data_collator=CompletionCollator(tokenizer), callbacks=[CheckFinite()])
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    updated = any(not torch.equal(tracked[name], p.detach().cpu()) for name, p in model.named_parameters() if name in tracked)
    if not updated:
        raise RuntimeError("LoRA parameters did not change; refusing successful-run status")
    metrics = {**result.metrics, **trainer.evaluate(), "adapter_parameters_changed": updated,
               "wall_seconds": time.monotonic() - started,
               "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
               "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
               "best_checkpoint": trainer.state.best_model_checkpoint,
               "best_validation_loss": trainer.state.best_metric}
    if any(not math.isfinite(v) for v in metrics.values() if isinstance(v, float)):
        raise RuntimeError("Nonfinite final metrics")
    trainer.save_model(str(out / "adapter"))
    tokenizer.save_pretrained(out / "adapter")
    trainer.save_state()
    write_json(out / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
