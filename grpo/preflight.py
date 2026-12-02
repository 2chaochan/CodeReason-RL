"""Check data, pinned Trainer API, CUDA and judge before paid model runs."""
import argparse
import inspect
from pathlib import Path
import shutil

from grpo.common import (check_lengths, environment, load_config, load_data,
                         merged_identity, write_json)
from grpo.backend import create_backend, options
from grpo.train import training_arguments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=Path(__file__).parent / "configs/default.json")
    parser.add_argument("--skip-judge", action="store_true", help="Environment-only check; not real-RL readiness")
    parser.add_argument("--cpu-check", action="store_true", help="Developer API check only, no CUDA certification")
    options(parser)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    env = environment(require_cuda=not args.cpu_check)
    from trl import GRPOTrainer
    import torch
    cfg = load_config(args.config)
    api = inspect.signature(GRPOTrainer.__init__).parameters
    if not {"model", "args", "reward_funcs", "train_dataset", "processing_class", "peft_config"} <= set(api):
        raise RuntimeError("Unexpected GRPOTrainer API")
    actual = training_arguments(cfg, args.output.parent / "api-check-unused", cpu=args.cpu_check)
    if actual.loss_type != "grpo" or actual.scale_rewards != "group":
        raise RuntimeError("Unexpected GRPO loss/normalization")
    splits, data = load_data(args.data_version)
    model_info, lengths = None, None
    if args.model:
        model_info = merged_identity(args.model)
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
        lengths = {s: check_lengths(rows, tokenizer, cfg["max_prompt_tokens"]) for s,rows in splits.items()}
    backend = None if args.skip_judge else create_backend(args)
    disk_parent = args.output.parent.resolve()
    while not disk_parent.exists():
        disk_parent = disk_parent.parent
    report = {"environment": env, "data": data, "model": model_info, "lengths": lengths,
              "config": cfg, "judge": backend.identity if backend else None,
              "gpu_check_performed": not args.cpu_check, "backward_or_generation_tested": False,
              "bf16_supported": torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False,
              "disk_path_checked": str(disk_parent), "free_disk_bytes": shutil.disk_usage(disk_parent).free,
              "cuda_memory_free_total": list(torch.cuda.mem_get_info()) if torch.cuda.is_available() else None,
              "note": "Only actual GRPO smoke can certify model fit/backward/save/resume on this GPU."}
    write_json(args.output, report)
    print(report)


if __name__ == "__main__":
    main()
