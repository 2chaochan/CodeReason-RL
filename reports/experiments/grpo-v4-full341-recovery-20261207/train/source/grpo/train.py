"""Single-GPU GRPO from a certified SFT merge. Run with python -m grpo.train."""
import argparse
from collections import Counter
import math
from pathlib import Path
import subprocess
import sys
import time

from grpo.common import (ROOT, append_json, check_lengths, digest, environment, fingerprint,
                         load_config, load_data, load_model, merged_identity, read_json,
                         source_hashes, training_schedule, write_json)
from grpo.backend import create_backend, options
from codereason.rewards.execution import group_metrics, rewards
from grpo.recovery import verify_checkpoint,rollback_journals,preserved_rng,reliable_trainer_class


class ExecutionReward:
    """TRL callable. Complete group alignment is checked before any judgement."""
    __name__ = "execution_reward"

    def __init__(self, rows, backend, mapping, group_size, output, eos_token_id, mock=False):
        self.rows = {r["task_id"]: r for r in rows}
        self.backend, self.mapping, self.group_size = backend, mapping, group_size
        self.output, self.eos_token_id, self.mock = Path(output), eos_token_id, mock
        self.groups = self.nonzero_groups = self.rollouts = 0
        self.unique_tasks = set()

    def __call__(self, prompts, completions, task_id, completion_ids=None, trainer_state=None, **kwargs):
        n = len(completions)
        if not n or n % self.group_size or len(task_id) != n or len(prompts) != n:
            raise ValueError("Incomplete GRPO reward group")
        for start in range(0, n, self.group_size):
            ids = task_id[start:start+self.group_size]
            if len(set(ids)) != 1:
                raise ValueError("Group mixes task ids")
        if any(not isinstance(c, str) or p != self.rows[t]["prompt"] for p, c, t in zip(prompts, completions, task_id)):
            raise ValueError("Expected plain text completions and aligned original prompts")
        if self.mock:
            values = [i % self.group_size / (self.group_size-1) for i in range(n)]
            judgements = [None] * n
            components = [{"mock": True, "selected": value} for value in values]
        else:
            judgements = self.backend.batch([(c, self.rows[t]) for c, t in zip(completions, task_id)])
            if len(judgements) != n or any(r["task_id"] != t for r, t in zip(judgements, task_id)):
                raise ValueError("Judge response alignment")
            components = [rewards(r) for r in judgements]
            values = [r[self.mapping] for r in components]
        step = getattr(trainer_state, "global_step", None)
        for i, (text, task, result, component) in enumerate(zip(completions, task_id, judgements, components)):
            ids = completion_ids[i] if completion_ids is not None else []
            append_json(self.output / "rollouts.jsonl", {"optimizer_step_before_update": step,
                        "task_id": task, "completion": text, "judgement": result, "rewards": component,
                        "selected_reward": values[i], "truncated": not ids or ids[-1] != self.eos_token_id})
        for start in range(0, n, self.group_size):
            stats = group_metrics(values[start:start+self.group_size])
            self.groups += 1
            self.nonzero_groups += not stats["zero_variance"]
            append_json(self.output / "groups.jsonl", {"optimizer_step_before_update": step,
                        "task_id": task_id[start], "reward_mapping": self.mapping,
                        "mock": self.mock, **stats})
        self.rollouts += n
        self.unique_tasks.update(task_id)
        return values


def training_arguments(cfg, output, cpu=False):
    from trl import GRPOConfig
    return GRPOConfig(
        output_dir=str(output), max_steps=cfg["max_steps"],
        per_device_train_batch_size=cfg["batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        generation_batch_size=cfg["generation_batch_size"], num_generations=cfg["num_generations"],
        max_completion_length=cfg["max_completion_length"], temperature=cfg["temperature"], top_p=cfg["top_p"],
        beta=cfg["beta"], learning_rate=cfg["learning_rate"],
        loss_type="grpo", scale_rewards="group", num_iterations=1, epsilon=0.2,
        disable_dropout=True, mask_truncated_completions=False,
        bf16=not cpu and cfg["dtype"] == "bf16", fp16=not cpu and cfg["dtype"] == "fp16", use_cpu=cpu,
        gradient_checkpointing=not cpu, gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="adamw_torch", lr_scheduler_type="constant", warmup_steps=0,
        eval_strategy="no", save_strategy="steps", save_steps=cfg["save_steps"], save_total_limit=3,
        save_only_model=False, logging_steps=1, logging_nan_inf_filter=False, report_to="none",
        remove_unused_columns=False, dataloader_num_workers=0, seed=cfg["seed"], data_seed=cfg["seed"],
        use_vllm=False, push_to_hub=False)


def lora_configuration(cfg):
    from peft import LoraConfig
    return LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=0.0,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                      bias="none", task_type="CAUSAL_LM")


def make_monitor(tokenizer, validation, backend, out, cfg, mock=False):
    import torch
    from transformers import TrainerCallback
    from grpo.common import evaluation_mode
    from grpo.evaluate import evaluate_model

    class Monitor(TrainerCallback):
        def __init__(self):
            self.last_eval = -1
            self.best = read_json(out / "best.json") if (out / "best.json").exists() else None
            self.tracked = {}

        def anchor(self, model):
            tokens = tokenizer(validation[0]["prompt"], add_special_tokens=False, return_tensors="pt").to(model.device)
            with evaluation_mode(model), torch.no_grad(), model.disable_adapter():
                return model(**tokens, logits_to_keep=1).logits.float().cpu()

        def on_train_begin(self, args, state, control, model=None, **kwargs):
            # Called after checkpoint loading, so updates are measured for this segment.
            self.tracked = {n: p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}
            self.reference_logits = self.anchor(model)
            if not self.tracked or any(p.requires_grad for n,p in model.named_parameters() if "lora_" not in n):
                raise RuntimeError("Expected only new RL LoRA parameters to be trainable")
            # A checkpoint saved before an interrupted validation can finish that
            # validation after reload. Evaluation never consumes training RNG.
            if not mock and state.global_step and (state.global_step % cfg['eval_steps']==0 or state.global_step==args.max_steps):
                self.validate(model,state.global_step)

        def on_log(self, args, state, control, logs=None, **kwargs):
            if any(not math.isfinite(v) for v in (logs or {}).values() if isinstance(v, (int, float))):
                raise RuntimeError("Nonfinite GRPO metric")

        def validate(self, model, step):
            directory = out / "validation" / f"step-{step:06d}"
            attempt = 0
            while (directory / f"attempt-{attempt}").exists():
                attempt += 1
            with preserved_rng():
                metrics = evaluate_model(model, tokenizer, validation, backend, directory / f"attempt-{attempt}", cfg["max_completion_length"])
            self.last_eval = step
            if self.best is None or metrics["pass_at_1"] > self.best["pass_at_1"]:
                # Immutable weight directories + atomic pointer: interruption while
                # saving a new best cannot corrupt the previously selected adapter.
                relative = f"best_adapter/step-{step:06d}-attempt-{attempt}"
                model.save_pretrained(out / relative, safe_serialization=True)
                tokenizer.save_pretrained(out / relative)
                self.best = {"step": step, "adapter_directory": relative,
                             "adapter_sha256": digest(out / relative / "adapter_model.safetensors"), **metrics}
                write_json(out / "best.json", self.best)

        def on_step_end(self, args, state, control, model=None, **kwargs):
            if state.global_step==args.max_steps or (not mock and state.global_step % cfg['eval_steps']==0):
                control.should_save=True

        def on_save(self,args,state,control,model=None,**kwargs):
            verify_checkpoint(out/f'checkpoint-{state.global_step}',read_json(out/'run.json')['fingerprint'])
            if not mock and (state.global_step % cfg['eval_steps']==0 or state.global_step==args.max_steps):
                self.validate(model, state.global_step)

        def on_train_end(self, args, state, control, model=None, **kwargs):
            if not mock and state.global_step != self.last_eval:
                self.validate(model, state.global_step)
            self.updated = any(not torch.equal(self.tracked[n], p.detach().cpu()) for n,p in model.named_parameters() if n in self.tracked)
            self.reference_unchanged = torch.allclose(self.reference_logits, self.anchor(model), atol=1e-5, rtol=1e-5)
            if not self.reference_unchanged:
                raise RuntimeError("Disabled RL adapter no longer reproduces the frozen SFT reference")
    return Monitor()


def validate_baseline(path, model, data, backend, cfg):
    report, metrics = read_json(path / "run.json"), read_json(path / "metrics.json")
    if (report["debug_subset"] or report["adapter"] is not None or metrics["rows"] != 87
            or report["model"] != model or report["data"] != data or report["judge"] != backend.identity
            or any(report["config"][k] != cfg[k] for k in ("dtype", "max_completion_length", "max_prompt_tokens"))):
        raise ValueError("Baseline must be the same merged SFT, full validation subset and evaluation protocol")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reward", required=True, choices=("binary", "dense"))
    parser.add_argument("--stage", required=True, choices=("mock", "smoke", "pilot", "full"))
    parser.add_argument("--config", type=Path, default=Path(__file__).parent / "configs/default.json")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--resume-from-checkpoint", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--pilot-run", type=Path)
    options(parser)
    args = parser.parse_args()
    env = environment()
    cfg = load_config(args.config)
    if args.max_steps is not None:
        if args.max_steps < 1 or args.stage not in ("pilot", "full"):
            parser.error("Positive --max-steps applies to pilot/full only")
        cfg["max_steps"] = args.max_steps
    if args.stage in ("smoke", "mock"):
        cfg["max_steps"] = cfg["save_steps"] = 3
    elif args.stage == "pilot":
        cfg["max_steps"] = args.max_steps or cfg["pilot_steps"]
        cfg["save_steps"] = min(cfg["save_steps"], cfg["max_steps"])
    if args.stage == "mock":
        cfg["max_completion_length"] = min(64, cfg["max_completion_length"])
    splits, data = load_data(args.data_version)
    train, validation = splits["train"], splits["validation"]
    if args.stage in ("smoke", "mock"):
        train, validation = train[:20], validation[:8]
    identity_model = merged_identity(args.model)
    if args.data_version == "v3" and read_json(ROOT/"data/manifests/mbpp_grpo.v3.json")["binding"]["profile_model_manifest_sha256"] != identity_model["manifest_sha256"]:
        raise ValueError("V3 difficulty profile belongs to a different SFT initialization")
    backend = None if args.stage == "mock" else create_backend(args)
    if args.stage == "full":
        if not args.baseline or not args.pilot_run:
            raise ValueError("Full training requires --baseline and --pilot-run")
        validate_baseline(args.baseline, identity_model, data, backend, cfg)
        pilot, pm = read_json(args.pilot_run / "run.json"), read_json(args.pilot_run / "metrics.json")
        pc = pilot["identity"]
        if (pc["stage"] != "pilot" or pc["reward"] != args.reward or pc["model"] != identity_model
                or pc["data"] != data or pc["judge"] != backend.identity
                or any(pc["config"][k] != cfg[k] for k in cfg if k not in ("max_steps", "save_steps"))
                or not pm["adapter_parameters_changed"] or pm["nonzero_groups"] == 0):
            raise ValueError("Pilot must demonstrate effective learning with the same experiment configuration")
    identity = {"model": identity_model, "data": data, "stage": args.stage, "reward": args.reward,
                "config": cfg, "judge": backend.identity if backend else {"kind": "mock-no-execution"},
                "code": source_hashes(), "packages": env["packages"]}
    run_fingerprint = fingerprint(identity)
    out = args.output.resolve()
    if args.resume_from_checkpoint:
        checkpoint = args.resume_from_checkpoint.resolve()
        previous = read_json(out / "run.json")
        if (previous["fingerprint"] != run_fingerprint or checkpoint.parent != out
                or not all((checkpoint / name).exists() for name in ("trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth"))):
            raise ValueError("Resume requires identical configuration and an optimizer checkpoint in this run")
        step=verify_checkpoint(checkpoint,run_fingerprint)
        rollback_journals(out,step)
    elif out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "run.json", {"identity": identity, "fingerprint": run_fingerprint, "environment": env})
    (out / "requirements.actual.txt").write_text(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True), encoding="utf-8")
    for name in source_hashes():
        target = out / "source" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / name).read_bytes())
    import torch
    from datasets import Dataset
    from transformers import set_seed
    from trl import GRPOTrainer
    set_seed(cfg["seed"])
    model, tokenizer = load_model(args.model, cfg["dtype"], require_merge=False)
    model.config.use_cache = False
    lengths = {s: check_lengths(rows, tokenizer, cfg["max_prompt_tokens"]) for s,rows in (("train", train), ("validation", validation))}
    write_json(out / "lengths.json", lengths)
    schedule = training_schedule(train)
    write_json(out / "sampling.json", {"unique_training_tasks": len(train), "slots": len(schedule),
                                      "schedule_sha256": fingerprint(schedule),
                                      "slot_counts": dict(Counter(r["task_id"] for r in schedule))})
    reward = ExecutionReward(train, backend, args.reward, cfg["num_generations"], out, tokenizer.eos_token_id, args.stage == "mock")
    if args.resume_from_checkpoint:
        import json
        for line in (out/'groups.jsonl').read_text(encoding='utf8').splitlines():
            group=json.loads(line);reward.groups+=1;reward.nonzero_groups+=not group['zero_variance'];reward.unique_tasks.add(group['task_id'])
        reward.rollouts=sum(1 for _ in (out/'rollouts.jsonl').open(encoding='utf8'))
    prior_nonzero=reward.nonzero_groups
    monitor = make_monitor(tokenizer, validation, backend, out, cfg, args.stage == "mock")
    # Pass an unwrapped merged SFT base + NEW PEFT config. TRL disables this new
    # adapter for reference logits, yielding SFT rather than the original Base.
    trainer = reliable_trainer_class(GRPOTrainer)(model=model, args=training_arguments(cfg, out), reward_funcs=reward,
                          train_dataset=Dataset.from_list(schedule),
                          processing_class=tokenizer, peft_config=lora_configuration(cfg), callbacks=[monitor])
    if trainer.ref_model is not None or set(trainer.model.peft_config) != {"default"}:
        raise RuntimeError("Unexpected TRL reference adapter configuration")
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    result = trainer.train(resume_from_checkpoint=str(args.resume_from_checkpoint) if args.resume_from_checkpoint else None)
    if reward.nonzero_groups>prior_nonzero and not monitor.updated:
        raise RuntimeError("Nonzero-advantage groups produced no LoRA parameter update")
    trainer.save_model(out / "adapter")
    tokenizer.save_pretrained(out / "adapter")
    trainer.save_state()
    metrics = {**result.metrics, "stage": args.stage, "reward_mapping": args.reward,
               "optimizer_steps": trainer.state.global_step, "adapter_parameters_changed": monitor.updated,
               "frozen_sft_reference_unchanged": monitor.reference_unchanged,
               "groups": reward.groups, "nonzero_groups": reward.nonzero_groups, "rollouts": reward.rollouts,
               "unique_tasks": len(reward.unique_tasks), "best_validation": monitor.best,
               "wall_seconds": time.monotonic()-started,
               "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
               "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
               "counts_scope": "committed optimizer history; rolled-back journal tails preserved under resume-history"}
    write_json(out / "metrics.json", metrics)
    print(metrics)


if __name__ == "__main__":
    main()
