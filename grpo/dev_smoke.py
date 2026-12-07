"""CPU integration test with a random tiny Qwen3 and mock rewards; no RLVR claim."""
import argparse
import os
from pathlib import Path
import time
from grpo.common import environment, fresh_directory, source_hashes, training_schedule, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--weighted-data", action="store_true", help="Exercise repeated curriculum slots through real TRL sampling")
    parser.add_argument('--validation-failure',action='store_true',help='Inject validation failure after checkpoint save, then verify exact recovery')
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM, PreTrainedTokenizerFast, AutoModelForCausalLM, set_seed
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from datasets import Dataset
    from peft import PeftModel
    from trl import GRPOTrainer
    from grpo.train import ExecutionReward, training_arguments, lora_configuration, make_monitor
    from grpo.recovery import reliable_trainer_class
    torch.set_num_threads(2)
    set_seed(123)
    out = fresh_directory(args.output)
    backend = Tokenizer(WordLevel({"[PAD]": 0, "[EOS]": 1, "[UNK]": 2,
                                   **{f"t{i}": i+3 for i in range(61)}}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]", eos_token="[EOS]", unk_token="[UNK]", padding_side="left")
    tokenizer.model_input_names = ["input_ids", "attention_mask"]
    model = Qwen3ForCausalLM(Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64,
                            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                            head_dim=16, max_position_embeddings=128, eos_token_id=1, pad_token_id=0))
    model.save_pretrained(out / "base", safe_serialization=True)
    tokenizer.save_pretrained(out / "base")
    cfg = {"max_steps": 2, "batch_size": 1, "gradient_accumulation_steps": 2,
           "generation_batch_size": 2, "num_generations": 2, "max_completion_length": 8,
           "temperature": .8, "top_p": .95, "beta": .01, "learning_rate": .01,
           "dtype": "bf16", "save_steps": 1, "eval_steps": 1, "seed": 123, "lora_r": 2, "lora_alpha": 4}
    rows = [{"task_id": f"fixture_{i}", "prompt": f"t0 t1 t{i+2}"} for i in range(4)]
    if args.weighted_data:
        for row, weight in zip(rows, (3, 2, 1, 1)):
            row["sampling_weight"] = weight
    schedule = training_schedule(rows)
    write_json(out/'run.json',{'fingerprint':'tiny-development-fixture'})
    started = time.monotonic()
    def build(fail_validation=False):
        set_seed(123)  # Every independent comparison starts from identical LoRA initialization.
        base = AutoModelForCausalLM.from_pretrained(out / "base", local_files_only=True)
        bridge = ExecutionReward(rows, None, "dense", 2, out, tokenizer.eos_token_id, mock=True)
        monitor = make_monitor(tokenizer, rows[:1], None, out, cfg, mock=not args.validation_failure)
        if args.validation_failure:
            from grpo.recovery import verify_checkpoint,preserved_rng
            def validate(model,step):
                verify_checkpoint(out/f'checkpoint-{step}','tiny-development-fixture')
                with preserved_rng():
                    torch.rand(3)
                    if fail_validation:raise RuntimeError('INJECTED_VALIDATION_OUTAGE')
                monitor.last_eval=step
            monitor.validate=validate
        trainer = reliable_trainer_class(GRPOTrainer)(model=base, args=training_arguments(cfg, out, cpu=True), reward_funcs=bridge,
                              train_dataset=Dataset.from_list(schedule), processing_class=tokenizer,
                              peft_config=lora_configuration(cfg), callbacks=[monitor])
        if trainer.ref_model is not None or set(trainer.model.peft_config) != {"default"}:
            raise AssertionError("Unexpected KL reference configuration")
        return trainer, bridge, monitor
    trainer, bridge, monitor = build()
    trainer.train()
    assert monitor.updated and monitor.reference_unchanged and bridge.nonzero_groups == 2
    original = {k: v.detach().cpu().clone() for k,v in trainer.model.named_parameters() if v.requires_grad}
    trainer.save_model(out / "adapter")
    reloaded = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(out / "base"), out / "adapter")
    for name, parameter in reloaded.named_parameters():
        if name in original:
            assert torch.equal(parameter.detach().cpu(), original[name])
    anchor = tokenizer(rows[0]["prompt"], return_tensors="pt")
    reloaded.eval()
    with torch.no_grad():
        before_merge = reloaded(**anchor, logits_to_keep=1).logits
        merged = reloaded.merge_and_unload(safe_merge=True).eval()
        after_merge = merged(**anchor, logits_to_keep=1).logits
    assert torch.allclose(before_merge, after_merge, atol=1e-6, rtol=1e-5)
    del trainer, reloaded
    if args.validation_failure:
        failed,_,_=build(fail_validation=True)
        try:failed.train()
        except RuntimeError as error:
            if str(error)!='INJECTED_VALIDATION_OUTAGE':raise
        else:raise AssertionError('Expected injected validation outage')
        from grpo.recovery import verify_checkpoint
        assert verify_checkpoint(out/'checkpoint-1','tiny-development-fixture')==1
        del failed
    trainer, resumed_bridge, resumed_monitor = build()
    trainer.train(resume_from_checkpoint=str(out / "checkpoint-1"))
    assert trainer.state.global_step == 2 and resumed_monitor.updated and resumed_monitor.reference_unchanged
    differences = [float((p.detach().cpu()-original[n]).abs().max()) for n,p in trainer.model.named_parameters() if n in original]
    if max(differences) > 1e-6:
        raise AssertionError(f"Resume differs from uninterrupted training: {max(differences)}")
    report = {"passed": True, "kind": "random tiny Qwen3 / CPU / mock rewards only",
              'validation_failure_after_complete_checkpoint_tested':args.validation_failure,
              "weighted_sampling": args.weighted_data, "unique_tasks": len(rows), "sampling_slots": len(schedule),
              "optimizer_steps": 2, "num_generations": 2, "adapter_updated": True,
              "saved_adapter_reloaded": True, "resume_from_step": 1, "resume_final_step": 2,
              "tiny_fp32_merge_logits_verified": True, "implementation_sha256": source_hashes(),
              "resume_max_parameter_difference": max(differences), "frozen_reference_unchanged": True,
              "environment": environment(require_cuda=False), "wall_seconds": time.monotonic()-started,
              "not_tested": "4B model merge, CUDA memory/throughput, real online GRPO or final benchmark scores"}
    write_json(args.report, report)
    print(report)


if __name__ == "__main__":
    main()
