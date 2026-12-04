"""Merge the selected SFT adapter on the cloud machine; no quantized merge."""
import argparse
from pathlib import Path
import time

from grpo.common import (BASE_REVISION, SFT_SHA256, digest, environment, fresh_directory,
                         load_data, read_json, write_json)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    env = environment(require_cuda=args.device == "cuda")
    if read_json(args.base / "download_manifest.json") != {"repo": "Qwen/Qwen3-4B-Base", "revision": BASE_REVISION}:
        raise ValueError("Wrong base model revision")
    if digest(args.adapter / "adapter_model.safetensors") != SFT_SHA256:
        raise ValueError("Expected the archived best SFT adapter, checkpoint-350")
    out = fresh_directory(args.output)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    started = time.monotonic()
    # FP32 merge validation avoids masking an incorrect merge with BF16 tolerances.
    base = AutoModelForCausalLM.from_pretrained(args.base, local_files_only=True, trust_remote_code=False,
                                               torch_dtype=torch.float32, attn_implementation="sdpa").to(args.device)
    model = PeftModel.from_pretrained(base, args.adapter, local_files_only=True, is_trainable=False).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.adapter, local_files_only=True, trust_remote_code=False)
    rows, _ = load_data()
    anchors = [rows["validation"][i]["prompt"] for i in (0, 1, 2)]
    inputs = [tokenizer(p, add_special_tokens=False, return_tensors="pt").to(args.device) for p in anchors]
    with torch.inference_mode():
        before = [model(**x, logits_to_keep=1).logits.float().cpu() for x in inputs]
    merged = model.merge_and_unload(safe_merge=True).eval()
    with torch.inference_mode():
        after = [merged(**x, logits_to_keep=1).logits.float().cpu() for x in inputs]
    errors = [float((a-b).abs().max()) for a,b in zip(before, after)]
    if not all(torch.allclose(a, b, atol=0.001, rtol=0.0001) for a,b in zip(before, after)):
        raise RuntimeError(f"FP32 merge logits mismatch: {errors}; output not certified")
    merged.to(torch.bfloat16).save_pretrained(out, safe_serialization=True, max_shard_size="2GB")
    tokenizer.save_pretrained(out)
    files = {p.name: digest(p) for p in sorted(out.iterdir()) if p.is_file()}
    write_json(out / "merge_manifest.json", {
        "base_revision": BASE_REVISION, "sft_adapter_sha256": SFT_SHA256,
        "merge_logits_verified": True, "verification_dtype": "fp32", "saved_dtype": "bf16",
        "anchor_source": "first three verified validation prompts; no test execution/checkpoint selection",
        "max_logit_errors": errors, "files": files, "environment": env,
        "wall_seconds": time.monotonic()-started,
        "note": "Merged unquantized base + SFT adapter; differs from the earlier NF4 SFT diagnostic loading."})
    print(f"Verified SFT merge saved to {out}")


if __name__ == "__main__":
    main()
